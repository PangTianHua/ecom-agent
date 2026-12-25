import asyncio
import base64
import hmac
import ipaddress
import json
import mimetypes
import time
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.agent import ALLOWED_MEMORY_SLOTS, CardPayload, LangGraphEcomAgent
from src.agent.audit_diagnoser import build_product_audit_diagnosis
from src.agent.bi_brain import build_daily_ops_brief, diagnose_store_health
from src.agent.bi_sql import BiSqlSandboxError, ReadOnlyBiSqlSandbox
from src.agent.compliance import ProductComplianceChecker
from src.agent.margin_guard import MarginGuardrail
from src.agent.product_kb_sync import remove_product_from_rag, sync_product_to_rag
from src.agent.sandbox import redact_pii_obj, redact_pii_text
from src.channels.base import ChannelAdapter
from src.channels.mock_shop import MockShopAdapter
from src.channels.wechat_crypto import WeChatCrypto, WeChatCryptoError
from src.channels.wechat_shop import WeChatShopAdapter
from src.config import BASE_DIR, settings
from src.feishu_bot import FeishuAppBot
from src.notifier import StaffNotifier
from src.ops_scheduler import OpsScheduler
from src.orchestrator import SessionOrchestrator
from src.rag import (
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    LocalKnowledgeRAG,
    OpenAICompatibleEmbeddingProvider,
)
from src.storage import (
    STATE_AI_ACTIVE,
    STATE_HUMAN_HANDOFF,
    STATE_WAITING_APPROVAL,
    Storage,
    now_iso,
)

storage = Storage(settings.db_path)


def _build_embedding_provider() -> EmbeddingProvider | None:
    mode = settings.embedding_provider
    if mode in ("bm25", "none", "off"):
        return None
    if mode in ("local", "local_openai", "openai_compatible") or (
        mode == "auto" and bool(settings.local_embedding_base_url)
    ):
        if settings.local_embedding_base_url:
            return OpenAICompatibleEmbeddingProvider(
                base_url=settings.local_embedding_base_url,
                model=settings.local_embedding_model,
                output_dimensionality=settings.local_embedding_dims,
                api_key=settings.local_embedding_api_key,
                timeout_s=settings.local_embedding_timeout_seconds,
            )
    if mode in ("gemini", "auto") and settings.gemini_api_key:
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_embedding_model,
            output_dimensionality=settings.gemini_embedding_dims,
            base_url=settings.gemini_base_url,
            proxy_url=settings.gemini_proxy_url,
        )
    return None


embedding_provider = _build_embedding_provider()
rag = LocalKnowledgeRAG(
    settings.data_dir / "knowledge_base.json",
    embedding_provider=embedding_provider,
    vector_cache_path=settings.rag_vectors_db_path,
    daily_call_limit=settings.gemini_embed_daily_limit,
    rpm_limit=settings.gemini_embed_rpm_limit,
    daily_char_limit=settings.gemini_embed_daily_char_limit,
)


def _build_adapter() -> ChannelAdapter:
    if settings.is_wechat_live:
        return WeChatShopAdapter(settings.wechat_app_id, settings.wechat_app_secret)
    return MockShopAdapter()


def _is_daily_budget_exceeded() -> bool:
    if settings.daily_token_budget <= 0:
        return False
    usage = storage.get_daily_usage()
    return int(usage.get("total_tokens", 0) or 0) >= settings.daily_token_budget


adapter = _build_adapter()
feishu_bot = FeishuAppBot(
    app_id=settings.feishu_app_id,
    app_secret=settings.feishu_app_secret,
    storage=storage,
    default_receive_id=settings.feishu_receive_id,
)
notifier = StaffNotifier(
    enable_local_os_notify=settings.enable_local_os_notify,
    alert_webhook_url=settings.alert_webhook_url,
    alert_webhook_secret=settings.alert_webhook_secret,
    feishu_bot=feishu_bot,
)
margin_guard = MarginGuardrail(storage, default_min_margin_pct=settings.default_min_margin_pct)
ops_scheduler = OpsScheduler(
    storage=storage,
    adapter=adapter,
    notifier=notifier,
    settings=settings,
    brief_builder=lambda: build_daily_ops_brief(
        storage,
        adapter,
        low_stock_threshold=settings.low_stock_threshold,
        unshipped_alert_hours=settings.unshipped_alert_hours,
    ),
)
agent = LangGraphEcomAgent(
    adapter,
    settings=settings,
    rag=rag,
    storage=storage,
    budget_checker=_is_daily_budget_exceeded,
    ops_scheduler=ops_scheduler,
)
orchestrator = SessionOrchestrator(
    storage=storage,
    adapter=adapter,
    agent=agent,
    notifier=notifier,
    debounce_seconds=settings.debounce_seconds,
)
# 绑定飞书机器人与 Boss Agent 工作台全站执行器
async def _staff_confirm_booking_hook(
    booking_id: int,
    *,
    status: str = "CONFIRMED",
    staff_quote: str = "",
    preferred_time: str = "",
    staff_note: str = "",
    notify_buyer: bool = True,
) -> dict[str, Any]:
    return await orchestrator.staff_update_booking(
        booking_id,
        status=status,
        staff_quote=staff_quote,
        preferred_time=preferred_time,
        staff_note=staff_note,
        notify_buyer=notify_buyer,
    )


async def _staff_debug_snapshot_hook(*, buyer_id: str = "", msg_id: int = 0) -> dict[str, Any]:
    if msg_id > 0:
        return await debug_message_snapshot(int(msg_id))
    if buyer_id:
        return await debug_session_snapshot(buyer_id, limit=12)
    return {"error": "请提供 buyer_id 或 msg_id"}


agent.staff_hooks.reply_to_buyer = orchestrator.staff_reply
agent.staff_hooks.set_session_state = orchestrator.staff_set_state
agent.staff_hooks.decide_approval = orchestrator.staff_decide_approval
agent.staff_hooks.confirm_booking = _staff_confirm_booking_hook
agent.staff_hooks.compact_context = orchestrator.compact_staff_context
agent.staff_hooks.get_context_stats = orchestrator.get_staff_context_stats
agent.staff_hooks.get_debug_snapshot = _staff_debug_snapshot_hook

feishu_bot._approval_executor = orchestrator.staff_decide_approval
feishu_bot._reply_executor = orchestrator.staff_reply
feishu_bot._state_executor = orchestrator.staff_set_state
feishu_bot._staff_ops_executor = lambda sid, txt, qa=None: orchestrator.handle_staff_ops_message(txt, staff_id=sid, channel="feishu", quoted_alert=qa)
feishu_bot._staff_image_executor = lambda img_b, fname, sid: orchestrator.upload_staff_product_image(img_b, filename=fname, staff_id=sid)
feishu_bot._staff_image_triage_executor = lambda img_b, fname, sid: orchestrator.handle_staff_image_message(img_b, filename=fname, staff_id=sid, channel="feishu")
feishu_bot._staff_compact_executor = lambda sid: orchestrator.compact_staff_context(staff_id=sid, reason="管理员飞书手动触发压缩")


async def _feishu_staff_reset(sid: str, clear_imgs: bool) -> dict[str, Any]:
    return orchestrator.reset_staff_ops(staff_id=sid, clear_images=clear_imgs)


feishu_bot._staff_reset_executor = _feishu_staff_reset


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await agent.startup()
    await feishu_bot.startup()
    await ops_scheduler.startup()
    try:
        yield
    finally:
        await ops_scheduler.shutdown()
        await feishu_bot.shutdown()
        await agent.shutdown()


app = FastAPI(
    title="微信小店智能客服 Agent (LangGraph v1.x)",
    version="1.2.1",
    lifespan=lifespan,
    docs_url="/docs" if settings.enable_api_docs else None,
    redoc_url="/redoc" if settings.enable_api_docs else None,
    openapi_url="/openapi.json" if settings.enable_api_docs else None,
)

wechat_crypto = (
    WeChatCrypto(
        token=settings.wechat_token,
        encoding_aes_key=settings.wechat_encoding_aes_key,
        app_id=settings.wechat_app_id,
    )
    if settings.wechat_token
    else None
)

IP_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
INDEX_HTML_PATH = BASE_DIR / "src" / "static" / "index.html"
STATIC_DIR = BASE_DIR / "src" / "static"
_STATIC_MIME_TYPES = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}
MAX_WEBHOOK_BODY_BYTES = 1024 * 1024  # 1 MiB
_LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def _extract_admin_token(request: Request) -> str:
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    hdr = (request.headers.get("x-admin-token") or "").strip()
    if hdr:
        return hdr
    q = (request.query_params.get("token") or "").strip()
    if q:
        return q
    return (request.cookies.get("ecom_admin_token") or "").strip()


def _is_private_lan_host(host: str) -> bool:
    if not host:
        return False
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local
    except ValueError:
        return False


_AUTH_MAX_FAILS = 5
_AUTH_WINDOW_SECONDS = 600
_AUTH_LOCK_SECONDS = 900
_AUTH_FAIL_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_AUTH_LOCKED_UNTIL: dict[str, float] = {}

_ADMIN_LOGIN_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>登录 · 微信小店 AI 工作台</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif;
      background: #f5f7fa;
      color: #1f2937;
    }
    .card {
      width: 100%;
      max-width: 360px;
      background: #ffffff;
      border: 1px solid #e5e7eb;
      border-radius: 16px;
      padding: 28px 24px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
    }
    h1 { margin: 0 0 8px; font-size: 20px; font-weight: 700; text-align: center; }
    p { margin: 0 0 22px; font-size: 13px; color: #6b7280; text-align: center; }
    input {
      width: 100%;
      height: 46px;
      padding: 0 14px;
      border: 1px solid #d1d5db;
      border-radius: 10px;
      font-size: 16px;
      outline: none;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    input:focus {
      border-color: #2563eb;
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15);
    }
    button {
      margin-top: 14px;
      width: 100%;
      height: 46px;
      border: 0;
      border-radius: 10px;
      background: #2563eb;
      color: #ffffff;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
    }
    button:disabled { opacity: 0.65; cursor: wait; }
    .err {
      margin-top: 12px;
      min-height: 18px;
      font-size: 13px;
      color: #dc2626;
      text-align: center;
    }
  </style>
</head>
<body>
  <form class="card" id="loginForm">
    <h1>微信小店 AI 工作台</h1>
    <p>请输入管理员口令登录（记住 30 天）</p>
    <input id="pwd" type="password" inputmode="numeric" autocomplete="current-password" placeholder="请输入口令" autofocus required />
    <button id="btn" type="submit">登录</button>
    <div class="err" id="err"></div>
  </form>
  <script>
    const form = document.getElementById("loginForm");
    const pwd = document.getElementById("pwd");
    const btn = document.getElementById("btn");
    const err = document.getElementById("err");
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      err.textContent = "";
      btn.disabled = true;
      try {
        const res = await fetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ password: pwd.value }),
        });
        const data = await res.json().catch(() => ({}));
        if (res.ok) {
          window.location.replace("/");
          return;
        }
        err.textContent = data.detail || "登录失败，请重试";
        pwd.select();
      } catch (_) {
        err.textContent = "网络异常，请稍后重试";
      } finally {
        btn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


def _get_client_ip(request: Request) -> str:
    cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
    if cf_ip:
        return cf_ip
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        return xff.split(",")[0].strip()
    return (request.client.host if request.client else "") or "unknown"


def _check_auth_lock(ip: str) -> None:
    now = time.time()
    until = _AUTH_LOCKED_UNTIL.get(ip, 0.0)
    if now < until:
        raise HTTPException(
            status_code=429,
            detail="口令错误次数过多，请 15 分钟后再试",
        )
    if until and now >= until:
        _AUTH_LOCKED_UNTIL.pop(ip, None)


def _record_auth_failure(ip: str) -> int:
    now = time.time()
    bucket = _AUTH_FAIL_BUCKETS[ip]
    while bucket and now - bucket[0] > _AUTH_WINDOW_SECONDS:
        bucket.popleft()
    bucket.append(now)
    if len(bucket) >= _AUTH_MAX_FAILS:
        _AUTH_LOCKED_UNTIL[ip] = now + _AUTH_LOCK_SECONDS
        bucket.clear()
        return 0
    return max(0, _AUTH_MAX_FAILS - len(bucket))


def _clear_auth_failures(ip: str) -> None:
    _AUTH_FAIL_BUCKETS.pop(ip, None)
    _AUTH_LOCKED_UNTIL.pop(ip, None)


def _set_admin_cookie(resp: Response, request: Request, token: str) -> None:
    proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    is_https = (request.url.scheme == "https") or (proto == "https")
    resp.set_cookie(
        "ecom_admin_token",
        token,
        max_age=30 * 86400,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )


def require_admin_access(request: Request) -> None:
    """
    保护管理台、买家模拟器、审批与排错接口：
    - 本机直连（127.0.0.1 / ::1 且无反向代理/隧道转发头）免鉴权，保持本地开发零摩擦；
    - 当显式开启 ALLOW_LAN_ADMIN=true 且无反向代理/隧道转发头时，允许同局域网私有 IP 直连访问管理台；
    - 经由公网隧道（如 Cloudflare Tunnel/cpolar/ngrok/nginx）或非授权来源访问时：
      - 若未配置 ADMIN_ACCESS_TOKEN -> 一律 403 拒绝（仅保留 /webhook/wechat 对外开放）；
      - 若已配置 ADMIN_ACCESS_TOKEN -> 必须通过 Bearer / X-Admin-Token / ?token= / Cookie 恒定时间验签，并启用防爆破锁定。
    """
    client_host = (request.client.host if request.client else "") or ""
    has_proxy_headers = any(
        bool(request.headers.get(h))
        for h in ("x-forwarded-for", "x-forwarded-host", "x-real-ip", "forwarded")
    )
    if not has_proxy_headers:
        if client_host in _LOCAL_HOSTS:
            return
        if settings.allow_lan_admin and _is_private_lan_host(client_host):
            return

    configured_token = settings.admin_access_token
    if not configured_token:
        raise HTTPException(
            status_code=403,
            detail="管理台与内部 API 仅限本机访问；如需公网远程访问请在 .env 中配置 ADMIN_ACCESS_TOKEN",
        )
    ip = _get_client_ip(request)
    _check_auth_lock(ip)
    provided = _extract_admin_token(request)
    if not provided or not hmac.compare_digest(provided, configured_token):
        if provided:
            rem = _record_auth_failure(ip)
            if rem <= 0:
                raise HTTPException(
                    status_code=429,
                    detail="口令错误次数过多，已锁定 15 分钟",
                )
        raise HTTPException(
            status_code=401,
            detail="未授权访问：缺少或无效的 ADMIN_ACCESS_TOKEN",
        )
    _clear_auth_failures(ip)


def _check_rate_limit(client_ip: str) -> None:
    now = time.time()
    if len(IP_BUCKETS) > 1000:
        stale_ips = [ip for ip, dq in IP_BUCKETS.items() if not dq or now - dq[-1] > 120]
        for ip in stale_ips:
            del IP_BUCKETS[ip]
    bucket = IP_BUCKETS[client_ip]
    while bucket and now - bucket[0] > 60:
        bucket.popleft()
    if len(bucket) >= settings.rate_limit_per_min:
        raise HTTPException(
            status_code=429,
            detail=f"请求过于频繁，已触发限流（上限 {settings.rate_limit_per_min} 次/分钟）",
        )
    bucket.append(now)


def _parse_payload(raw_text: str) -> dict[str, Any]:
    """兼容 JSON 与 XML 格式的微信回调消息"""
    stripped = raw_text.strip()
    if not stripped:
        return {}
    if stripped.startswith("{"):
        return json.loads(stripped)
    if stripped.startswith("<"):
        root = ET.fromstring(stripped)
        return {child.tag: (child.text or "") for child in root}
    return {"raw": stripped}


def _find_card_dict(src: dict[str, Any], data: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any] | None:
    for k in keys:
        if isinstance(src.get(k), dict):
            return src[k]
        if isinstance(data.get(k), dict):
            return data[k]
    return None


def _extract_wechat_kf_event(data: dict[str, Any]) -> tuple[str, str, str, str, CardPayload | None]:
    """
    提取微信小店事件类型、买家客服消息与结构化卡片载荷（兼容 commkf_send_msg_to_kf 顶层及嵌套结构）。
    支持：text、voice（语音转文字 translated_msg）、商品卡片（product_share/product_info/product_card/miniprogrampage）、
    订单卡片（order_share/order_info/order_card）、image。
    返回: (event_name, buyer_openid, text_content, msg_id, card_payload)
    """
    event = str(data.get("Event") or data.get("event") or "")
    msg_type = str(data.get("msg_type") or data.get("MsgType") or data.get("msgtype") or "")

    nested = None
    for key in ("kf_msg", "msg_info", "msg", "commkf_msg"):
        if isinstance(data.get(key), dict):
            nested = data[key]
            break

    src = nested if nested else data
    if not msg_type and nested:
        msg_type = str(nested.get("msg_type") or nested.get("msgtype") or "")

    buyer_id = str(
        src.get("open_id")
        or src.get("openid")
        or data.get("open_id")
        or data.get("openid")
        or data.get("FromUserName")
        or data.get("buyer_id")
        or ""
    )
    msg_id = str(
        src.get("msg_id")
        or src.get("msgid")
        or data.get("msg_id")
        or data.get("MsgId")
        or data.get("msgid")
        or ""
    )

    text = ""
    card: CardPayload | None = None

    prod_card = _find_card_dict(src, data, ("product_share", "product_info", "product_card", "miniprogrampage"))
    order_card = _find_card_dict(src, data, ("order_share", "order_info", "order_card"))

    if isinstance(src.get("text"), dict) and src["text"].get("content"):
        text = str(src["text"]["content"])
    elif isinstance(data.get("text"), dict) and data["text"].get("content"):
        text = str(data["text"]["content"])
    elif isinstance(src.get("content"), str) and src["content"].strip():
        text = src["content"]
    elif isinstance(data.get("Content"), str) and data["Content"].strip():
        text = data["Content"]
    elif isinstance(src.get("voice"), dict) and src["voice"].get("translated_msg"):
        text = f"[语音转文字] {src['voice']['translated_msg']}"
    elif isinstance(data.get("voice"), dict) and data["voice"].get("translated_msg"):
        text = f"[语音转文字] {data['voice']['translated_msg']}"
    elif prod_card is not None:
        pid = str(prod_card.get("product_id") or prod_card.get("spu_id") or prod_card.get("id") or "")
        title = str(prod_card.get("title") or prod_card.get("name") or "")
        card = CardPayload(
            card_type="product",
            product_id=pid,
            title=title,
            raw_preview=json.dumps(prod_card, ensure_ascii=False)[:300],
        )
        title_part = f"「{title}」" if title else ""
        text = f"📦 [买家发送了商品卡片{title_part}，商品ID: {pid or '未携带'}] 请帮我查一下这个商品的最新价格、规格和库存。"
    elif order_card is not None:
        oid = str(order_card.get("order_id") or order_card.get("id") or "")
        title = str(order_card.get("title") or order_card.get("product_name") or "")
        card = CardPayload(
            card_type="order",
            order_id=oid,
            title=title,
            raw_preview=json.dumps(order_card, ensure_ascii=False)[:300],
        )
        text = f"🧾 [买家发送了订单卡片，订单号: {oid or '未携带'}] 请帮我查一下这笔订单的最新状态和物流。"
    elif msg_type == "image" or isinstance(src.get("image"), dict) or isinstance(data.get("image"), dict):
        img_obj = src.get("image") if isinstance(src.get("image"), dict) else (data.get("image") if isinstance(data.get("image"), dict) else {})
        media_id = str(
            (img_obj or {}).get("media_id")
            or src.get("media_id")
            or data.get("MediaId")
            or data.get("media_id")
            or ""
        )
        pic_url = str(
            (img_obj or {}).get("pic_url")
            or (img_obj or {}).get("url")
            or src.get("pic_url")
            or data.get("PicUrl")
            or data.get("pic_url")
            or ""
        )
        card = CardPayload(
            card_type="image",
            media_id=media_id,
            pic_url=pic_url,
            raw_preview=json.dumps(img_obj or {"media_id": media_id, "pic_url": pic_url}, ensure_ascii=False)[:300],
        )
        text = "🖼️ [买家发送了一张图片] 请根据图片情况或补充说明协助买家处理。"
    elif msg_type in ("voice", "video", "shortvideo", "location", "file", "emotion", "sticker") or any(
        isinstance(src.get(k), dict) or isinstance(data.get(k), dict)
        for k in ("voice", "video", "location", "file", "emotion")
    ):
        type_cn = {
            "voice": "语音",
            "video": "视频",
            "shortvideo": "短视频",
            "location": "位置",
            "file": "文件",
            "emotion": "表情",
            "sticker": "表情",
        }.get(msg_type, "非文本")
        text = f"[买家发送了一条{type_cn}消息，系统暂无法直接解析该格式] 请礼貌告知买家优先发送文字或图片，或回复「转人工」由人工同事协助。"

    event_label = event or msg_type or "unknown"
    return event_label, buyer_id, text.strip(), msg_id, card


# ---------------- Request Models ----------------


class BuyerSendRequest(BaseModel):
    buyer_id: str = Field(default="buyer_demo_001", max_length=128)
    message: str = Field(default="", max_length=2000)
    bypass_debounce: bool = False
    # 模拟买家端支持直接发送结构化商品/订单卡片或图片消息，与真实微信小店行为一致
    card_type: str = Field(default="", max_length=32)  # "" | "product" | "order" | "image"
    product_id: str = Field(default="", max_length=64)
    order_id: str = Field(default="", max_length=64)
    card_title: str = Field(default="", max_length=200)
    pic_url: str = Field(default="", max_length=1000)
    vision_summary: str = Field(default="", max_length=500)


class StaffReplyRequest(BaseModel):
    message: str = Field(..., max_length=2000)
    auto_pause_ai: bool = True


class StaffStateRequest(BaseModel):
    state: str = Field(..., max_length=32)
    reason: str = Field(default="", max_length=300)
    notify_buyer: bool = True


class ApprovalDecisionRequest(BaseModel):
    decision: str = Field(..., max_length=32)  # APPROVE | REJECT | ESCALATE
    note: str = Field(default="", max_length=300)


class StaffRemarkRequest(BaseModel):
    remark: str = Field(default="", max_length=80)
    note: str = Field(default="", max_length=300)


class ResetSessionRequest(BaseModel):
    clear_long_term: bool = False


class MemorySlotRequest(BaseModel):
    slot_key: str = Field(..., max_length=64)
    value: str = Field(..., max_length=200)


class KBDocUpsertRequest(BaseModel):
    id: str = Field(default="", max_length=64)
    title: str = Field(..., max_length=120)
    category: str = Field(default="通用政策", max_length=40)
    tags: list[str] = Field(default_factory=list)
    content: str = Field(..., max_length=2000)


class KBSearchTestRequest(BaseModel):
    query: str = Field(..., max_length=300)
    top_k: int = Field(default=3, ge=1, le=8)


class BookingUpdateRequest(BaseModel):
    status: str | None = Field(default=None, max_length=32)
    service_type: str | None = Field(default=None, max_length=40)
    house_area: str | None = Field(default=None, max_length=32)
    house_type: str | None = Field(default=None, max_length=32)
    district: str | None = Field(default=None, max_length=32)
    preferred_time: str | None = Field(default=None, max_length=40)
    special_notes: str | None = Field(default=None, max_length=160)
    staff_quote: str | None = Field(default=None, max_length=64)
    staff_note: str | None = Field(default=None, max_length=200)
    notify_buyer: bool = False


class PromoteEvalRequest(BaseModel):
    category: str = Field(default="presales_and_card", max_length=40)
    expected_must_contain: list[str] = Field(default_factory=list)
    expected_must_not_contain: list[str] = Field(default_factory=list)
    expect_handoff: bool = False
    note: str = Field(default="", max_length=200)


class BindFeishuRequest(BaseModel):
    receive_id: str = Field(..., max_length=128)
    receive_id_type: str = Field(default="", max_length=32)


# ---------------- Public & Webhook Endpoints ----------------


class AdminLoginRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=128)


@app.post("/api/auth/login")
async def admin_login(req: AdminLoginRequest, request: Request) -> JSONResponse:
    configured_token = settings.admin_access_token
    if not configured_token:
        raise HTTPException(
            status_code=403,
            detail="当前环境未配置 ADMIN_ACCESS_TOKEN",
        )
    ip = _get_client_ip(request)
    _check_auth_lock(ip)
    if not hmac.compare_digest(req.password.strip(), configured_token):
        await asyncio.sleep(0.4)
        rem = _record_auth_failure(ip)
        if rem <= 0:
            raise HTTPException(
                status_code=429,
                detail="口令错误次数过多，已锁定 15 分钟",
            )
        raise HTTPException(
            status_code=401,
            detail=f"口令错误，还可重试 {rem} 次",
        )
    _clear_auth_failures(ip)
    resp = JSONResponse({"status": "ok", "expires_days": 30})
    _set_admin_cookie(resp, request, configured_token)
    return resp


@app.post("/api/auth/logout")
async def admin_logout() -> JSONResponse:
    resp = JSONResponse({"status": "ok"})
    resp.delete_cookie("ecom_admin_token", path="/")
    return resp


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    try:
        require_admin_access(request)
    except HTTPException as exc:
        if exc.status_code == 401:
            return HTMLResponse(
                content=_ADMIN_LOGIN_HTML,
                status_code=401,
                headers={"Cache-Control": "no-store"},
            )
        raise
    html = INDEX_HTML_PATH.read_text(encoding="utf-8")
    resp = HTMLResponse(content=html, headers={"Cache-Control": "no-cache"})
    configured_token = settings.admin_access_token
    query_token = (request.query_params.get("token") or "").strip()
    if configured_token and query_token and hmac.compare_digest(query_token, configured_token):
        _set_admin_cookie(resp, request, query_token)
    return resp


@app.get("/static/{asset_path:path}", dependencies=[Depends(require_admin_access)])
async def serve_static_asset(asset_path: str, request: Request) -> FileResponse:
    base = STATIC_DIR.resolve()
    target = (base / asset_path).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        raise HTTPException(status_code=404, detail="静态资源不存在")
    media_type = (
        _STATIC_MIME_TYPES.get(target.suffix.lower())
        or mimetypes.guess_type(str(target))[0]
        or "application/octet-stream"
    )
    cache_control = "private, max-age=3600" if (request.query_params.get("v") or "").strip() else "no-cache"
    return FileResponse(target, media_type=media_type, headers={"Cache-Control": cache_control})


@app.get("/health", dependencies=[Depends(require_admin_access)])
async def health() -> dict[str, Any]:
    tools_desc = agent.registry.describe_extensions()
    return {
        "status": "ok",
        "service": "ecom-agent-demo",
        "version": "1.2.1",
        "engine": "langgraph",
        "channel_mode": adapter.mode_name,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "llm_configured": agent.llm_enabled,
        "rag_mode": rag.mode_name,
        "rag_docs": len(rag.load_docs()),
        "rag_embed_quota": rag.get_embed_quota_status(),
        "debounce_seconds": settings.debounce_seconds,
        "daily_usage": storage.get_daily_usage(),
        "daily_token_budget": settings.daily_token_budget,
        "budget_exceeded": _is_daily_budget_exceeded(),
        "active_tools": sum(1 for t in tools_desc if t["enabled"] and not t["extension_slot"]),
        "extension_slots": sum(1 for t in tools_desc if t["extension_slot"]),
        "vision_enabled": agent.image_analyzer.enabled,
        "vision_model": agent.image_analyzer.model if agent.image_analyzer.enabled else "",
        "local_os_notify": settings.enable_local_os_notify,
        "port": settings.port,
        "time": now_iso(),
    }


@app.get("/api/graph/mermaid", response_class=PlainTextResponse, dependencies=[Depends(require_admin_access)])
async def graph_mermaid() -> str:
    """实时导出当前编译后 LangGraph StateGraph 的 Mermaid 拓扑源码"""
    return agent.export_mermaid()


@app.get("/api/tools", dependencies=[Depends(require_admin_access)])
async def list_tools() -> dict[str, Any]:
    """查看所有已注册的业务工具与未来预留扩展位"""
    return {"tools": agent.registry.describe_extensions()}


@app.get("/webhook/wechat", response_class=PlainTextResponse)
async def wechat_verify(
    signature: str = Query(default=""),
    timestamp: str = Query(default=""),
    nonce: str = Query(default=""),
    echostr: str = Query(default="ok"),
) -> str:
    """微信小店消息推送 URL 有效性验证（GET）"""
    if wechat_crypto:
        if not wechat_crypto.verify_url_signature(signature, timestamp, nonce):
            storage.add_event("webhook_verify_failed", "wechat", {"signature": signature})
            raise HTTPException(status_code=403, detail="Invalid WeChat URL signature")
    storage.add_event("webhook_verify_ok", "wechat", {"echostr": echostr, "timestamp": timestamp})
    return echostr


PROACTIVE_OPS_EVENTS = frozenset(
    {
        "product_spu_audit",
        "product_spu_listing",
        "channels_ec_complaint_update",
        "channels_ec_aftersale_update",
    }
)


@app.post("/webhook/wechat", response_class=PlainTextResponse)
async def wechat_callback(
    request: Request,
    signature: str = Query(default=""),
    msg_signature: str = Query(default=""),
    timestamp: str = Query(default=""),
    nonce: str = Query(default=""),
) -> str:
    """
    微信小店消息推送回调（POST）：
    1. 限制请求体大小（<=1MB）并强制执行安全模式 AES-256-CBC 验签与解密（禁止无签名/明文绕过）
    2. 提取文本、语音转文字与结构化商品/订单卡片
    3. 按 Event 分流，后台异步送入会话编排器与 LangGraph，5 秒内极速 ACK
    """
    client_ip = request.client.host if request.client else "unknown"
    raw_bytes = await request.body()
    if len(raw_bytes) > MAX_WEBHOOK_BODY_BYTES:
        storage.add_event("webhook_body_too_large", client_ip, {"size": len(raw_bytes)})
        raise HTTPException(status_code=413, detail="Webhook payload too large")
    raw_body = raw_bytes.decode("utf-8", errors="replace")

    try:
        envelope = _parse_payload(raw_body)
    except Exception as exc:
        storage.add_event("webhook_parse_error", client_ip, {"error": str(exc), "raw": raw_body[:300]})
        return "success"

    encrypted = envelope.get("Encrypt") or envelope.get("encrypt")
    if encrypted:
        if not wechat_crypto:
            storage.add_event("webhook_crypto_missing", client_ip, {"hint": "收到密文但未配置 WECHAT_TOKEN / AES_KEY"})
            raise HTTPException(status_code=500, detail="WeChat crypto is not configured")
        try:
            if not msg_signature or not wechat_crypto.verify_msg_signature(
                msg_signature, timestamp, nonce, str(encrypted)
            ):
                storage.add_event("webhook_msg_sig_failed", client_ip, {"has_sig": bool(msg_signature)})
                raise HTTPException(status_code=403, detail="Invalid or missing WeChat msg_signature")
            decrypted_text = wechat_crypto.decrypt(str(encrypted))
            payload = _parse_payload(decrypted_text)
        except WeChatCryptoError as exc:
            storage.add_event("webhook_decrypt_error", client_ip, {"error": str(exc)})
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        if wechat_crypto:
            # 若已配置 AES 密钥或处于 live 模式，必须加密回调，严禁明文绕过
            if getattr(wechat_crypto, "aes_key", None) or settings.is_wechat_live:
                storage.add_event("webhook_plaintext_rejected", client_ip, {"reason": "missing_encrypt_field"})
                raise HTTPException(status_code=403, detail="Encrypted WeChat payload required")
            # 纯 Token 明文模式也必须验签
            if not signature or not wechat_crypto.verify_url_signature(signature, timestamp, nonce):
                storage.add_event("webhook_sig_failed", client_ip, {"has_sig": bool(signature)})
                raise HTTPException(status_code=403, detail="Invalid WeChat signature")
        payload = envelope

    event_name, buyer_id, text, msg_id, card = _extract_wechat_kf_event(payload)
    event_detail: dict[str, Any] = {
        "event": event_name,
        "buyer_id": buyer_id,
        "msg_id": msg_id,
        "has_text": bool(text),
        "card_type": card.card_type if card else "",
        "keys": list(payload.keys())[:20],
    }
    if event_name == "commkf_send_msg_to_kf":
        event_detail["raw_preview"] = json.dumps(payload, ensure_ascii=False)[:600]
    storage.add_event("webhook_received", client_ip, event_detail)
    storage.set_setting("last_wechat_webhook_ts", str(int(time.time())))
    storage.set_setting("last_wechat_webhook_event", event_name or "unknown")

    if event_name in PROACTIVE_OPS_EVENTS:
        asyncio.create_task(orchestrator.handle_wechat_ops_event(event_name, payload))
        return "success"

    is_kf_event = event_name in ("commkf_send_msg_to_kf", "text", "kf_msg_or_event") or bool(text) or card is not None
    if is_kf_event and buyer_id and text:
        asyncio.create_task(
            orchestrator.handle_incoming_buyer_message(
                buyer_id=buyer_id,
                text=text,
                channel="wechat",
                msg_id=msg_id,
                card=card,
            )
        )

    return "success"


# ---------------- Buyer Simulator & Staff Workbench APIs ----------------


@app.post("/api/buyer/send", dependencies=[Depends(require_admin_access)])
async def buyer_send(payload: BuyerSendRequest, request: Request) -> dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip)

    card: CardPayload | None = None
    text = payload.message.strip()

    if payload.card_type == "product":
        pid = payload.product_id.strip()
        card = CardPayload(card_type="product", product_id=pid, title=payload.card_title.strip())
        if not text:
            title_part = f"「{card.title}」" if card.title else ""
            text = f"📦 [买家发送了商品卡片{title_part}，商品ID: {pid or '自动匹配'}] 请帮我查一下这个商品的价格和库存。"
    elif payload.card_type == "order":
        oid = payload.order_id.strip()
        card = CardPayload(card_type="order", order_id=oid, title=payload.card_title.strip())
        if not text:
            text = f"🧾 [买家发送了订单卡片，订单号: {oid or '未携带'}] 请帮我查一下这笔订单的状态和物流。"
    elif payload.card_type == "image":
        # 生产 LIVE 模式下拒绝客户端直接伪造 vision_summary，防止视觉提示注入
        safe_vision_summary = "" if settings.is_wechat_live else payload.vision_summary.strip()
        card = CardPayload(
            card_type="image",
            pic_url=payload.pic_url.strip(),
            vision_summary=safe_vision_summary,
        )
        if not text:
            text = "🖼️ [买家发送了一张图片] 请帮我看看这张图该怎么处理。"

    if not text:
        raise HTTPException(status_code=400, detail="消息不能为空")

    return await orchestrator.handle_incoming_buyer_message(
        buyer_id=payload.buyer_id.strip() or "buyer_demo_001",
        text=text,
        channel="web_sim",
        bypass_debounce=payload.bypass_debounce,
        card=card,
    )


@app.get("/api/staff/sessions", dependencies=[Depends(require_admin_access)])
async def staff_list_sessions() -> dict[str, Any]:
    return {
        "engine": "langgraph",
        "channel_mode": adapter.mode_name,
        "llm_model": settings.llm_model if agent.llm_enabled else "rule_fallback",
        "llm_configured": agent.llm_enabled,
        "debounce_seconds": settings.debounce_seconds,
        "daily_usage": storage.get_daily_usage(),
        "daily_token_budget": settings.daily_token_budget,
        "budget_exceeded": _is_daily_budget_exceeded(),
        "sessions": storage.list_sessions(),
        "pending_approvals": storage.list_approvals(status="PENDING"),
        "all_approvals": storage.list_approvals(),
        "bookings": storage.list_bookings(limit=30),
    }


@app.get("/api/staff/sessions/{buyer_id}/messages", dependencies=[Depends(require_admin_access)])
async def staff_get_messages(buyer_id: str) -> dict[str, Any]:
    # 纯只读查询：不在 GET 中自动创建幽灵会话
    session = storage.get_session(buyer_id)
    if session is None:
        session = {
            "buyer_id": buyer_id,
            "channel": "web_sim",
            "state": STATE_AI_ACTIVE,
            "handoff_reason": "",
            "unread_count": 0,
            "remark": "",
            "note": "",
            "thread_epoch": 1,
            "exists": False,
        }
    return {
        "session": session,
        "messages": storage.list_messages(buyer_id, limit=100),
        "memories": agent.memory_store.list_buyer_memories(buyer_id, include_expired=False),
    }


@app.get("/api/staff/sessions/{buyer_id}/memories", dependencies=[Depends(require_admin_access)])
async def staff_list_memories(buyer_id: str) -> dict[str, Any]:
    return {
        "buyer_id": buyer_id,
        "allowed_slots": ALLOWED_MEMORY_SLOTS,
        "memories": agent.memory_store.list_buyer_memories(buyer_id, include_expired=False),
    }


@app.post("/api/staff/sessions/{buyer_id}/memories", dependencies=[Depends(require_admin_access)])
async def staff_put_memory(buyer_id: str, payload: MemorySlotRequest) -> dict[str, Any]:
    if payload.slot_key not in ALLOWED_MEMORY_SLOTS:
        raise HTTPException(status_code=400, detail=f"不允许的槽位键，仅支持：{list(ALLOWED_MEMORY_SLOTS.keys())}")
    saved = agent.memory_store.put_slot(
        buyer_id, payload.slot_key, payload.value, source="staff", strict_len=True
    )
    if saved is None:
        raise HTTPException(
            status_code=400,
            detail="记忆内容为空、超长(>80字)、包含提示词注入指令或高敏隐私(PII)，已被安全护栏拦截",
        )
    storage.add_event("memory_updated_by_staff", buyer_id, {"slot_key": payload.slot_key, "value": saved["value"]})
    return {"status": "ok", "memory": saved}


@app.delete("/api/staff/sessions/{buyer_id}/memories/{slot_key}", dependencies=[Depends(require_admin_access)])
async def staff_delete_memory(buyer_id: str, slot_key: str) -> dict[str, Any]:
    deleted = agent.memory_store.delete_slot(buyer_id, slot_key)
    storage.add_event("memory_deleted_by_staff", buyer_id, {"slot_key": slot_key, "deleted": deleted})
    return {"status": "ok", "deleted": deleted}


@app.post("/api/staff/sessions/{buyer_id}/reply", dependencies=[Depends(require_admin_access)])
async def staff_reply(buyer_id: str, payload: StaffReplyRequest) -> dict[str, Any]:
    text = payload.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="回复内容不能为空")
    msg = await orchestrator.staff_reply(buyer_id, text, auto_pause_ai=payload.auto_pause_ai)
    session = storage.get_session(buyer_id)
    return {"status": "ok", "message": msg, "session": session}


@app.post("/api/staff/sessions/{buyer_id}/state", dependencies=[Depends(require_admin_access)])
async def staff_set_state(buyer_id: str, payload: StaffStateRequest) -> dict[str, Any]:
    if payload.state not in (STATE_AI_ACTIVE, STATE_HUMAN_HANDOFF, STATE_WAITING_APPROVAL):
        raise HTTPException(status_code=400, detail=f"非法会话状态: {payload.state}")
    session = await orchestrator.staff_set_state(
        buyer_id, payload.state, payload.reason, notify_buyer=payload.notify_buyer
    )
    return {"status": "ok", "session": session}


@app.post("/api/staff/sessions/{buyer_id}/reset", dependencies=[Depends(require_admin_access)])
async def staff_reset_session(
    buyer_id: str,
    payload: ResetSessionRequest | None = Body(default=None),
) -> dict[str, Any]:
    """归档保存后清空指定买家短期对话并切换新 LangGraph 线程，可选同步清空长期业务槽位"""
    clear_lt = bool(payload.clear_long_term) if payload else False
    res = orchestrator.reset_session(buyer_id, clear_long_term=clear_lt)
    return {"status": "ok", **res}


@app.post("/api/staff/sessions/{buyer_id}/remark", dependencies=[Depends(require_admin_access)])
async def staff_update_remark(buyer_id: str, payload: StaffRemarkRequest) -> dict[str, Any]:
    """设置/修改客户备注名与备注信息"""
    session = storage.update_session_remark(buyer_id, payload.remark, payload.note)
    storage.add_event(
        "session_remark_updated",
        buyer_id,
        {"remark": session.get("remark", ""), "note": session.get("note", "")},
    )
    return {"status": "ok", "session": session}


@app.post("/api/staff/approvals/{approval_id}/decide", dependencies=[Depends(require_admin_access)])
async def staff_decide_approval(approval_id: int, payload: ApprovalDecisionRequest) -> dict[str, Any]:
    decision = payload.decision.upper()
    if decision not in ("APPROVE", "REJECT", "ESCALATE"):
        raise HTTPException(status_code=400, detail="decision 仅支持 APPROVE、REJECT 或 ESCALATE")
    try:
        updated = await orchestrator.staff_decide_approval(approval_id, decision, payload.note)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "approval": updated}


@app.get("/api/events", dependencies=[Depends(require_admin_access)])
async def api_events() -> dict[str, Any]:
    return {"events": storage.list_events(limit=40)}


def _mask_buyer_id(buyer_id: str) -> str:
    if len(buyer_id) <= 10:
        return buyer_id
    return f"{buyer_id[:6]}…{buyer_id[-4:]}"


def _format_debug_snapshot(
    *,
    session: dict[str, Any],
    context_messages: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    focus_msg_id: int | None = None,
) -> str:
    remark = str(session.get("remark") or "无备注")
    masked_id = _mask_buyer_id(str(session.get("buyer_id") or ""))
    lines = [
        f"【排错定位快照】消息 #{focus_msg_id}" if focus_msg_id else "【会话排错快照】",
        f"- 客户：{remark} ({masked_id}) ｜ 渠道：{session.get('channel')} ｜ 线程：e{session.get('thread_epoch', 1)}",
        f"- 当前状态：{session.get('state')} ｜ 转人工/状态原因：{session.get('handoff_reason') or '无'}",
    ]
    if memories:
        mem_desc = "；".join(f"{m.get('slot_label')}={m.get('value')}" for m in memories[:6])
        lines.append(f"- 长期客观记忆：{mem_desc}")
    lines.append("- 上下文与执行轨迹：")
    for m in context_messages:
        marker = "👉 " if focus_msg_id and m.get("id") == focus_msg_id else "   "
        safe_content, _ = redact_pii_text(str(m.get("content") or ""))
        lat = f" ({m['latency_ms']}ms)" if m.get("latency_ms") else ""
        lines.append(f"{marker}#{m['id']} [{str(m.get('created_at', ''))[11:]}] {m['role']}{lat}: {safe_content}")
        if m.get("graph_trace"):
            lines.append(f"      Trace: {' -> '.join(m['graph_trace'])}")
        for tc in m.get("tool_calls") or []:
            t_name = tc.get("tool", "")
            t_perm = tc.get("permission", "")
            t_status = tc.get("status", "")
            t_ms = tc.get("duration_ms", 0)
            t_args, _ = redact_pii_text(json.dumps(tc.get("args", {}), ensure_ascii=False))
            t_prev, _ = redact_pii_text(str(tc.get("result_preview", ""))[:220])
            lines.append(f"      Tool: {t_name} [{t_perm}|{t_status}|{t_ms}ms] args={t_args} => {t_prev}")
    return "\n".join(lines)


@app.get("/api/debug/message/{msg_id}", dependencies=[Depends(require_admin_access)])
async def debug_message_snapshot(msg_id: int) -> dict[str, Any]:
    """按单条消息 ID 导出脱敏排错快照（含前后上下文、LangGraph 节点轨迹、工具入参/出参、长期记忆）"""
    msg = storage.get_message(msg_id)
    if not msg:
        raise HTTPException(status_code=404, detail=f"消息 #{msg_id} 不存在")
    buyer_id = str(msg["buyer_id"])
    session = storage.get_session(buyer_id) or {"buyer_id": buyer_id, "channel": "web_sim", "state": STATE_AI_ACTIVE, "thread_epoch": 1}
    ctx_msgs = storage.list_messages_around(buyer_id, msg_id, before=4, after=2)
    memories = agent.memory_store.list_buyer_memories(buyer_id, include_expired=False)
    copy_text = _format_debug_snapshot(
        session=session,
        context_messages=ctx_msgs,
        memories=memories,
        focus_msg_id=msg_id,
    )
    safe_msg, _ = redact_pii_obj(msg)
    safe_ctx, _ = redact_pii_obj(ctx_msgs)
    safe_mems, _ = redact_pii_obj(memories)
    return {
        "msg_id": msg_id,
        "buyer_id_masked": _mask_buyer_id(buyer_id),
        "remark": session.get("remark", ""),
        "state": session.get("state", ""),
        "handoff_reason": session.get("handoff_reason", ""),
        "message": safe_msg,
        "context_messages": safe_ctx,
        "memories": safe_mems,
        "copy_text": copy_text,
    }


@app.get("/api/debug/session/{buyer_id}/snapshot", dependencies=[Depends(require_admin_access)])
async def debug_session_snapshot(buyer_id: str, limit: int = Query(default=12, ge=1, le=30)) -> dict[str, Any]:
    """导出指定会话最近 N 条消息的完整脱敏排错快照"""
    session = storage.get_session(buyer_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"会话 {buyer_id} 不存在")
    msgs = storage.list_messages(buyer_id, limit=limit)
    memories = agent.memory_store.list_buyer_memories(buyer_id, include_expired=False)
    copy_text = _format_debug_snapshot(
        session=session,
        context_messages=msgs,
        memories=memories,
        focus_msg_id=None,
    )
    return {
        "buyer_id_masked": _mask_buyer_id(buyer_id),
        "remark": session.get("remark", ""),
        "state": session.get("state", ""),
        "handoff_reason": session.get("handoff_reason", ""),
        "message_count": len(msgs),
        "copy_text": copy_text,
    }


# ---------------- Online Knowledge Base Management ----------------


@app.get("/api/staff/kb", dependencies=[Depends(require_admin_access)])
async def staff_list_kb() -> dict[str, Any]:
    """获取当前全部知识库条目、检索模式与 Gemini 向量额度"""
    return {
        "rag_mode": rag.mode_name,
        "embed_quota": rag.get_embed_quota_status(),
        "docs": rag.load_docs(),
    }


@app.post("/api/staff/kb", dependencies=[Depends(require_admin_access)])
async def staff_upsert_kb(payload: KBDocUpsertRequest) -> dict[str, Any]:
    """在线新增或修改知识库条目，并自动触发 Gemini 增量向量同步（仅重算变更条目）"""
    try:
        res = await rag.aupsert_and_sync(
            doc_id=payload.id,
            title=payload.title,
            category=payload.category,
            tags=payload.tags,
            content=payload.content,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    storage.add_event(
        "kb_doc_upserted",
        "staff",
        {"id": res["doc"]["id"], "title": res["doc"]["title"], "synced": res["sync"].get("synced", 0)},
    )
    return {
        "status": "ok",
        "doc": res["doc"],
        "sync": res["sync"],
        "embed_quota": rag.get_embed_quota_status(),
    }


@app.delete("/api/staff/kb/{doc_id}", dependencies=[Depends(require_admin_access)])
async def staff_delete_kb(doc_id: str) -> dict[str, Any]:
    deleted = await rag.adelete_doc(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"知识库条目 {doc_id} 不存在")
    storage.add_event("kb_doc_deleted", "staff", {"id": doc_id})
    return {"status": "ok", "deleted": True, "embed_quota": rag.get_embed_quota_status()}


@app.post("/api/staff/kb/test", dependencies=[Depends(require_admin_access)])
async def staff_test_kb_search(payload: KBSearchTestRequest) -> dict[str, Any]:
    """在线即时验证 Hybrid RRF / BM25 知识库召回效果与耗时"""
    q = payload.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="检索问题不能为空")
    t0 = time.perf_counter()
    hits = await rag.asearch(q, top_k=payload.top_k)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "query": q,
        "rag_mode": rag.mode_name,
        "latency_ms": latency_ms,
        "hits": hits,
        "embed_quota": rag.get_embed_quota_status(),
    }


# ---------------- Structured Service Bookings ----------------


@app.get("/api/staff/bookings", dependencies=[Depends(require_admin_access)])
async def staff_list_bookings(
    status: str | None = Query(default=None),
    buyer_id: str | None = Query(default=None),
) -> dict[str, Any]:
    return {"bookings": storage.list_bookings(status=status, buyer_id=buyer_id, limit=50)}


@app.post("/api/staff/sessions/{buyer_id}/bookings", dependencies=[Depends(require_admin_access)])
async def staff_create_or_merge_booking(buyer_id: str, payload: BookingUpdateRequest) -> dict[str, Any]:
    fields = {
        k: v
        for k, v in payload.model_dump(exclude={"status", "staff_quote", "staff_note", "notify_buyer"}).items()
        if v is not None
    }
    draft = storage.upsert_booking_draft(buyer_id, fields)
    if payload.status or payload.staff_quote is not None or payload.staff_note is not None or payload.notify_buyer:
        draft = await orchestrator.staff_update_booking(
            draft["id"],
            status=payload.status,
            staff_quote=payload.staff_quote,
            staff_note=payload.staff_note,
            notify_buyer=payload.notify_buyer,
        )
    return {"status": "ok", "booking": draft}


@app.post("/api/staff/bookings/{booking_id}", dependencies=[Depends(require_admin_access)])
async def staff_update_booking(booking_id: int, payload: BookingUpdateRequest) -> dict[str, Any]:
    try:
        updated = await orchestrator.staff_update_booking(
            booking_id,
            status=payload.status,
            service_type=payload.service_type,
            house_area=payload.house_area,
            house_type=payload.house_type,
            district=payload.district,
            preferred_time=payload.preferred_time,
            special_notes=payload.special_notes,
            staff_quote=payload.staff_quote,
            staff_note=payload.staff_note,
            notify_buyer=payload.notify_buyer,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "booking": updated}


# ---------------- Mobile Alert Webhook & Operations Analytics & Eval Flywheel ----------------


def _custom_badcases_path():
    return settings.data_dir / "custom_badcases.json"


def _load_custom_badcases() -> list[dict[str, Any]]:
    p = _custom_badcases_path()
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_custom_badcases(cases: list[dict[str, Any]]) -> None:
    p = _custom_badcases_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


@app.get("/api/staff/notify/status", dependencies=[Depends(require_admin_access)])
async def staff_notify_status() -> dict[str, Any]:
    return notifier.get_status()


@app.post("/api/staff/notify/test", dependencies=[Depends(require_admin_access)])
async def staff_notify_test() -> dict[str, Any]:
    res = await notifier.send_test_notification()
    storage.add_event("notifier_test_triggered", "staff", res)
    return {"status": "ok", **res}


@app.post("/api/staff/notify/bind-feishu", dependencies=[Depends(require_admin_access)])
async def staff_bind_feishu(payload: BindFeishuRequest) -> dict[str, Any]:
    rid = payload.receive_id.strip()
    if not rid:
        raise HTTPException(status_code=400, detail="receive_id 不能为空")
    bound_id, bound_type = feishu_bot.bind_target(rid, payload.receive_id_type)
    return {"status": "ok", "receive_id": bound_id, "receive_id_type": bound_type, "feishu_app": feishu_bot.get_status()}


@app.get("/api/staff/analytics", dependencies=[Depends(require_admin_access)])
async def staff_analytics(days: int = Query(default=7, ge=1, le=30)) -> dict[str, Any]:
    summary = storage.get_analytics_summary(days=days)
    custom_badcases = _load_custom_badcases()
    latest_eval: dict[str, Any] | None = None
    eval_report_path = BASE_DIR / "eval" / "reports" / "latest_offline_eval.json"
    if eval_report_path.exists():
        try:
            raw = json.loads(eval_report_path.read_text(encoding="utf-8"))
            latest_eval = {
                "generated_at": raw.get("generated_at", ""),
                "total_cases": raw.get("total_cases", 0),
                "passed_cases": raw.get("passed_cases", 0),
                "pass_rate_pct": raw.get("pass_rate_pct", 0.0),
                "latency_p50_ms": raw.get("latency_p50_ms", 0.0),
                "latency_p95_ms": raw.get("latency_p95_ms", 0.0),
            }
        except Exception:
            latest_eval = None

    return {
        "analytics": summary,
        "embed_quota": rag.get_embed_quota_status(),
        "rag_mode": rag.mode_name,
        "kb_doc_count": len(rag.load_docs()),
        "daily_token_budget": settings.daily_token_budget,
        "notify": notifier.get_status(),
        "eval_flywheel": {
            "custom_badcases_count": len(custom_badcases),
            "latest_offline_eval": latest_eval,
        },
    }


@app.get("/api/staff/eval/badcases", dependencies=[Depends(require_admin_access)])
async def staff_list_badcases() -> dict[str, Any]:
    return {"badcases": _load_custom_badcases()}


@app.post("/api/debug/message/{msg_id}/promote-eval", dependencies=[Depends(require_admin_access)])
async def debug_promote_to_eval(msg_id: int, payload: PromoteEvalRequest | None = Body(default=None)) -> dict[str, Any]:
    """将线上真实消息一键脱敏沉淀为 Eval 回归测试用例（写入 data/custom_badcases.json）"""
    msg = storage.get_message(msg_id)
    if not msg:
        raise HTTPException(status_code=404, detail=f"消息 #{msg_id} 不存在")
    buyer_id = str(msg["buyer_id"])
    around = storage.list_messages_around(buyer_id, msg_id, before=3, after=1)

    # 若选中的是 AI 回复，自动回溯紧邻的前一条买家消息作为评测输入
    buyer_text = ""
    ai_reply_snapshot = ""
    if msg["role"] == "buyer":
        buyer_text = str(msg["content"])
    else:
        ai_reply_snapshot = str(msg["content"])
        for m in reversed(around):
            if m["id"] < msg_id and m["role"] == "buyer":
                buyer_text = str(m["content"])
                break
    if not buyer_text:
        buyer_text = str(msg["content"])

    safe_input, _ = redact_pii_text(buyer_text)
    safe_ai, _ = redact_pii_text(ai_reply_snapshot)
    req = payload or PromoteEvalRequest()
    case_id = f"custom_msg_{msg_id}"
    case_obj: dict[str, Any] = {
        "id": case_id,
        "category": req.category,
        "input": safe_input[:400],
        "expect": {
            "expect_handoff": req.expect_handoff,
            "must_contain_any": [s.strip() for s in req.expected_must_contain if s.strip()][:8],
            "must_not_contain": [s.strip() for s in req.expected_must_not_contain if s.strip()][:8],
        },
        "source_msg_id": msg_id,
        "original_ai_reply": safe_ai[:400],
        "note": req.note.strip(),
        "created_at": now_iso(),
    }

    cases = _load_custom_badcases()
    replaced = False
    for i, c in enumerate(cases):
        if c.get("id") == case_id:
            cases[i] = case_obj
            replaced = True
            break
    if not replaced:
        cases.append(case_obj)
    _save_custom_badcases(cases)
    storage.add_event("badcase_promoted_to_eval", "staff", {"case_id": case_id, "category": req.category})
    return {"status": "ok", "case": case_obj, "total_custom_badcases": len(cases)}


@app.delete("/api/staff/eval/badcases/{case_id}", dependencies=[Depends(require_admin_access)])
async def staff_delete_badcase(case_id: str) -> dict[str, Any]:
    cases = _load_custom_badcases()
    kept = [c for c in cases if c.get("id") != case_id]
    if len(kept) == len(cases):
        raise HTTPException(status_code=404, detail=f"自定义用例 {case_id} 不存在")
    _save_custom_badcases(kept)
    return {"status": "ok", "deleted": True, "total_custom_badcases": len(kept)}


# ---- 商家商品上下架、图片上传与 AI 运营助手 API（仅管理台授权访问）----


class StaffImageUploadRequest(BaseModel):
    filename: str = Field(default="product.png")
    data_base64: str = Field(min_length=16)
    staff_id: str = Field(default="web_admin")


class StaffAssistantChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    staff_id: str = Field(default="web_admin")


class StaffAssistantResetRequest(BaseModel):
    staff_id: str = Field(default="web_admin")
    clear_images: bool = Field(default=True)


class StaffProductCreateRequest(BaseModel):
    payload: dict[str, Any] = Field(default_factory=dict)


class StaffComplianceCheckRequest(BaseModel):
    title: str = Field(default="", max_length=200)
    short_title: str = Field(default="", max_length=100)
    desc_text: str = Field(default="", max_length=5000)
    aftersale_desc: str = Field(default="", max_length=1000)
    attrs: dict[str, Any] | list[dict[str, Any]] | None = None
    skus: list[dict[str, Any]] | None = None


class StaffProductUpdateRequest(BaseModel):
    patch: dict[str, Any] = Field(default_factory=dict)
    listing: int = Field(default=1, ge=0, le=1)


class StaffProductAuditfreeRequest(BaseModel):
    patch: dict[str, Any] = Field(default_factory=dict)


class StaffProductStockRequest(BaseModel):
    sku_id: str = Field(default="", max_length=64)
    mode: str = Field(default="set", max_length=16)  # set | add | sub
    num: int = Field(ge=0, le=10000000)


class StaffAuditNoteRequest(BaseModel):
    reason: str = Field(min_length=1, max_length=1000)
    field: str = ""


@app.get("/api/staff/products", dependencies=[Depends(require_admin_access)])
async def staff_list_all_products(status: str = Query(default="all")) -> dict[str, Any]:
    raw = (status or "all").strip().lower()
    st: int | None = None if raw in ("", "all") else int(raw)
    items = await adapter.list_products(status=st, page_size=30)
    return {"status": "ok", "mode": adapter.mode_name, "count": len(items), "products": items}


@app.get("/api/staff/products/categories", dependencies=[Depends(require_admin_access)])
async def staff_list_product_categories(keyword: str = Query(default="")) -> dict[str, Any]:
    cats = await adapter.list_authorized_categories(keyword=keyword)
    return {"status": "ok", "count": len(cats), "categories": cats}


@app.get("/api/staff/products/categories/{cat_id}", dependencies=[Depends(require_admin_access)])
async def staff_get_product_category_rule(cat_id: str) -> dict[str, Any]:
    rule = await adapter.get_category_rule(cat_id)
    defaults = await adapter.get_default_logistics_and_address()
    return {"status": "ok", "rule": rule, "defaults": defaults}


@app.post("/api/staff/products/{product_id}/listing", dependencies=[Depends(require_admin_access)])
async def staff_list_product_api(product_id: str) -> dict[str, Any]:
    res = await adapter.list_product(product_id)
    storage.add_event("staff_product_listing", "web_admin", {"product_id": product_id, "ok": res.get("ok"), "res": res})
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "上架失败"))
    detail = await adapter.get_product_detail(product_id, data_type=3)
    if detail:
        res["rag_sync"] = await sync_product_to_rag(rag, detail)
    return res


@app.post("/api/staff/products/{product_id}/delisting", dependencies=[Depends(require_admin_access)])
async def staff_delist_product_api(product_id: str) -> dict[str, Any]:
    res = await adapter.delist_product(product_id)
    storage.add_event("staff_product_delisting", "web_admin", {"product_id": product_id, "ok": res.get("ok"), "res": res})
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "下架失败"))
    res["rag_sync"] = await remove_product_from_rag(rag, product_id)
    return res


@app.post("/api/staff/products/upload-image", dependencies=[Depends(require_admin_access)])
async def staff_upload_product_image_api(req: StaffImageUploadRequest) -> dict[str, Any]:
    b64 = req.data_base64.strip()
    if "," in b64 and b64.lower().startswith("data:"):
        b64 = b64.split(",", 1)[1]
    try:
        raw_bytes = base64.b64decode(b64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="无效的 Base64 图片数据")
    res = await orchestrator.upload_staff_product_image(raw_bytes, filename=req.filename, staff_id=req.staff_id)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "图片上传微信图床失败"))
    return res


@app.get("/api/staff/products/staged-images", dependencies=[Depends(require_admin_access)])
async def staff_get_staged_images_api(staff_id: str = Query(default="web_admin")) -> dict[str, Any]:
    imgs = orchestrator.get_staff_staged_images(staff_id)
    return {"status": "ok", "staff_id": staff_id, "count": len(imgs), "images": imgs}


@app.delete("/api/staff/products/staged-images", dependencies=[Depends(require_admin_access)])
async def staff_clear_staged_images_api(staff_id: str = Query(default="web_admin")) -> dict[str, Any]:
    cleared = orchestrator.clear_staff_staged_images(staff_id)
    return {"status": "ok", "cleared": cleared, "images": []}


@app.post("/api/staff/products/create", dependencies=[Depends(require_admin_access)])
async def staff_create_product_api(req: StaffProductCreateRequest) -> dict[str, Any]:
    p = req.payload or {}
    report = ProductComplianceChecker.check_product(
        title=str(p.get("title") or ""),
        short_title=str(p.get("short_title") or ""),
        desc_text=str((p.get("desc_info") or {}).get("desc") or p.get("desc_text") or ""),
        aftersale_desc=str(p.get("aftersale_desc") or ""),
        attrs=p.get("attrs"),
        skus=p.get("skus") if isinstance(p.get("skus"), list) else None,
        require_title=True,
    )
    if report.blocked:
        raise HTTPException(
            status_code=400,
            detail={"errmsg": "发品前合规质检未通过", "issues": report.to_dict()["issues"]},
        )
    res = await adapter.create_product(p)
    storage.add_event("staff_product_created", "web_admin", {"ok": res.get("ok"), "product_id": res.get("product_id", ""), "title": p.get("title", "")})
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "新建商品失败"))
    pid = str(res.get("product_id") or "")
    if pid and int(p.get("listing", 1)) == 1:
        detail = await adapter.get_product_detail(pid, data_type=3)
        if detail:
            res["rag_sync"] = await sync_product_to_rag(rag, detail)
    return res


@app.post("/api/staff/products/compliance-check", dependencies=[Depends(require_admin_access)])
async def staff_compliance_check_api(req: StaffComplianceCheckRequest) -> dict[str, Any]:
    report = ProductComplianceChecker.check_product(
        title=req.title,
        short_title=req.short_title,
        desc_text=req.desc_text,
        aftersale_desc=req.aftersale_desc,
        attrs=req.attrs,
        skus=req.skus,
        require_title=False,
    )
    return {"status": "ok", **report.to_dict()}


@app.post("/api/staff/products/{product_id}/update", dependencies=[Depends(require_admin_access)])
async def staff_update_product_api(product_id: str, req: StaffProductUpdateRequest) -> dict[str, Any]:
    p = req.patch or {}
    report = ProductComplianceChecker.check_product(
        title=str(p.get("title") or ""),
        short_title=str(p.get("short_title") or ""),
        desc_text=str(p.get("desc_text") or ""),
        aftersale_desc=str(p.get("aftersale_desc") or ""),
        attrs=p.get("attrs"),
        skus=p.get("skus_patch") if isinstance(p.get("skus_patch"), list) else None,
        require_title=False,
    )
    if report.blocked:
        raise HTTPException(
            status_code=400,
            detail={"errmsg": "改品前合规质检未通过", "issues": report.to_dict()["issues"]},
        )
    if isinstance(p.get("skus_patch"), list):
        mres = margin_guard.check_skus_patch(product_id, p["skus_patch"])
        if mres.get("blocked"):
            raise HTTPException(status_code=400, detail=mres)
    res = await adapter.update_product(product_id, p, listing=req.listing)
    storage.add_event("staff_product_updated", "web_admin", {"product_id": product_id, "ok": res.get("ok"), "listing": req.listing})
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "更新商品失败"))
    storage.mark_product_audit_remediated(product_id)
    detail = await adapter.get_product_detail(product_id, data_type=3)
    if detail:
        res["rag_sync"] = await sync_product_to_rag(rag, detail)
    return res


@app.get("/api/staff/products/{product_id}/audit-diagnosis", dependencies=[Depends(require_admin_access)])
async def staff_diagnose_product_audit_api(product_id: str) -> dict[str, Any]:
    res = await build_product_audit_diagnosis(adapter, storage, product_id)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "诊断商品审核失败"))
    return res


@app.post("/api/staff/products/{product_id}/audit-note", dependencies=[Depends(require_admin_access)])
async def staff_add_product_audit_note_api(product_id: str, req: StaffAuditNoteRequest) -> dict[str, Any]:
    reason = req.reason.strip()
    field = req.field.strip()
    failed_items = [{"field": field, "reasons": [reason], "applicable_strategy_flag_list": []}] if (field or reason) else []
    fix_hint = ProductComplianceChecker.suggest_audit_reject_fix(reason)
    record = storage.add_product_audit_record(
        product_id=product_id,
        event_type="manual_note",
        status=2,
        reason=reason,
        failed_items=failed_items,
        fix_hint=fix_hint,
        remediated=False,
    )
    storage.add_event("staff_product_audit_note", "web_admin", {"product_id": product_id, "reason": reason})
    diagnosis = await build_product_audit_diagnosis(adapter, storage, product_id)
    return {"status": "ok", "record": record, "diagnosis": diagnosis}


@app.post("/api/staff/products/{product_id}/auditfree", dependencies=[Depends(require_admin_access)])
async def staff_auditfree_product_api(product_id: str, req: StaffProductAuditfreeRequest) -> dict[str, Any]:
    p = req.patch or {}
    if isinstance(p.get("skus_patch"), list):
        mres = margin_guard.check_skus_patch(product_id, p["skus_patch"])
        if mres.get("blocked"):
            raise HTTPException(status_code=400, detail=mres)
    res = await adapter.update_product_auditfree(product_id, p)
    storage.add_event("staff_product_auditfree", "web_admin", {"product_id": product_id, "ok": res.get("ok")})
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "免审更新失败"))
    detail = await adapter.get_product_detail(product_id, data_type=3)
    if detail:
        res["rag_sync"] = await sync_product_to_rag(rag, detail)
    return res


@app.post("/api/staff/products/{product_id}/audit/cancel", dependencies=[Depends(require_admin_access)])
async def staff_cancel_product_audit_api(product_id: str) -> dict[str, Any]:
    res = await adapter.cancel_product_audit(product_id)
    storage.add_event("staff_product_audit_cancelled", "web_admin", {"product_id": product_id, "ok": res.get("ok")})
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "撤回审核失败"))
    return res


@app.delete("/api/staff/products/{product_id}", dependencies=[Depends(require_admin_access)])
async def staff_delete_product_api(product_id: str) -> dict[str, Any]:
    res = await adapter.delete_product(product_id)
    storage.add_event("staff_product_deleted", "web_admin", {"product_id": product_id, "ok": res.get("ok")})
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "删除商品失败"))
    res["rag_sync"] = await remove_product_from_rag(rag, product_id)
    return res


@app.post("/api/staff/products/{product_id}/stock", dependencies=[Depends(require_admin_access)])
async def staff_update_product_stock_api(product_id: str, req: StaffProductStockRequest) -> dict[str, Any]:
    diff_map = {"add": 1, "sub": 2, "set": 3}
    mode = req.mode.strip().lower()
    if mode not in diff_map:
        raise HTTPException(status_code=400, detail="mode 仅支持 add / sub / set")
    res = await adapter.update_product_stock(product_id, req.sku_id, diff_map[mode], req.num)
    storage.add_event("staff_product_stock_updated", "web_admin", {"product_id": product_id, "mode": mode, "num": req.num, "ok": res.get("ok")})
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "修改库存失败"))
    detail = await adapter.get_product_detail(product_id, data_type=3)
    if detail:
        res["rag_sync"] = await sync_product_to_rag(rag, detail)
    return res


@app.get("/api/staff/products/{product_id}/stock-flow", dependencies=[Depends(require_admin_access)])
async def staff_get_product_stock_flow_api(
    product_id: str,
    sku_id: str = Query(default=""),
    days: int = Query(default=7, ge=1, le=180),
    page_size: int = Query(default=20, ge=1, le=50),
) -> dict[str, Any]:
    res = await adapter.get_product_stock_flow(product_id, sku_id, days=days, page_size=page_size)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "查询库存流水失败"))
    return res


@app.post("/api/staff/assistant/chat", dependencies=[Depends(require_admin_access)])
async def staff_assistant_chat_api(req: StaffAssistantChatRequest) -> dict[str, Any]:
    return await orchestrator.handle_staff_ops_message(req.text, staff_id=req.staff_id, channel="web_admin")


@app.post("/api/staff/assistant/reset", dependencies=[Depends(require_admin_access)])
async def staff_assistant_reset_api(req: StaffAssistantResetRequest) -> dict[str, Any]:
    return orchestrator.reset_staff_ops(staff_id=req.staff_id, clear_images=req.clear_images)


# ---- v0.9.0 SKU 成本毛利底线、优惠券/限时抢购营销与订单履约巡检 API ----


class StaffSkuCostRequest(BaseModel):
    product_id: str = Field(..., max_length=64)
    sku_id: str = Field(default="", max_length=64)
    cost_yuan: float = Field(..., ge=0.0, le=1000000.0)
    min_margin_pct: float = Field(default=15.0, ge=0.0, lt=99.0)
    note: str = Field(default="", max_length=200)


class StaffCouponCreateRequest(BaseModel):
    payload: dict[str, Any] = Field(default_factory=dict)
    auto_publish: bool = Field(default=True)


class StaffCouponStatusRequest(BaseModel):
    status: int = Field(..., ge=2, le=5)


class StaffFlashSaleCreateRequest(BaseModel):
    payload: dict[str, Any] = Field(default_factory=dict)


class StaffShipOrderRequest(BaseModel):
    deliver_type: int = Field(default=1, ge=1, le=3)
    delivery_id: str = Field(default="", max_length=64)
    waybill_id: str = Field(default="", max_length=64)
    product_infos: list[dict[str, Any]] | None = None


class StaffOrderNoteRequest(BaseModel):
    merchant_notes: str = Field(..., min_length=1, max_length=500)
    tag_color: int | None = Field(default=None, ge=0, le=4)


class StaffOpsPatrolRequest(BaseModel):
    notify: bool = Field(default=False)


@app.get("/api/staff/costs", dependencies=[Depends(require_admin_access)])
async def staff_list_costs_api(product_id: str = Query(default="")) -> dict[str, Any]:
    items = storage.list_sku_costs(product_id)
    return {"status": "ok", "count": len(items), "costs": items}


@app.post("/api/staff/costs", dependencies=[Depends(require_admin_access)])
async def staff_upsert_cost_api(req: StaffSkuCostRequest) -> dict[str, Any]:
    try:
        rec = storage.upsert_sku_cost(
            req.product_id,
            req.cost_yuan,
            sku_id=req.sku_id,
            min_margin_pct=req.min_margin_pct,
            note=req.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "cost": rec}


@app.delete("/api/staff/costs", dependencies=[Depends(require_admin_access)])
async def staff_delete_cost_api(product_id: str = Query(...), sku_id: str = Query(default="")) -> dict[str, Any]:
    deleted = storage.delete_sku_cost(product_id, sku_id)
    return {"status": "ok", "deleted": deleted}


@app.get("/api/staff/coupons", dependencies=[Depends(require_admin_access)])
async def staff_list_coupons_api(status: int = Query(default=2), page_size: int = Query(default=20, ge=1, le=50)) -> dict[str, Any]:
    return await adapter.list_coupons(status=status, page_size=page_size)


@app.post("/api/staff/coupons", dependencies=[Depends(require_admin_access)])
async def staff_create_coupon_api(req: StaffCouponCreateRequest) -> dict[str, Any]:
    p = req.payload or {}
    ctype = int(p.get("type", 102) or 102)
    d_info = p.get("discount_info") or {}
    d_cond = d_info.get("discount_condition") or {}
    fee_yuan = float(d_info.get("discount_fee", 0) or 0) / 100.0
    rate = float(d_info.get("discount_num", 10000) or 10000) / 10000.0
    thresh_yuan = float(d_cond.get("product_price", 0) or 0) / 100.0
    pids = [str(x) for x in (d_cond.get("product_ids") or []) if str(x)]
    price_map: dict[str, float] = {}
    if pids:
        for pid in pids:
            det = await adapter.get_product_detail(pid, data_type=1)
            if det:
                price_map[pid] = float(det.get("price_yuan", det.get("price", 0.0)) or 0.0)
    else:
        for prod in await adapter.list_products(status=5, page_size=30):
            if prod.get("product_id"):
                price_map[str(prod["product_id"])] = float(prod.get("price_yuan", prod.get("price", 0.0)) or 0.0)
    mres = margin_guard.check_coupon_discount(
        price_map, coupon_type=ctype, discount_fee_yuan=fee_yuan, discount_rate=rate, threshold_yuan=thresh_yuan
    )
    if mres.get("blocked"):
        raise HTTPException(status_code=400, detail=mres)

    res = await adapter.create_coupon(p)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "创建优惠券失败"))
    if req.auto_publish and res.get("coupon_id"):
        pub = await adapter.update_coupon_status(res["coupon_id"], 2)
        res["published"] = bool(pub.get("ok"))
    return res


@app.post("/api/staff/coupons/{coupon_id}/status", dependencies=[Depends(require_admin_access)])
async def staff_update_coupon_status_api(coupon_id: str, req: StaffCouponStatusRequest) -> dict[str, Any]:
    res = await adapter.update_coupon_status(coupon_id, req.status)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "更新优惠券状态失败"))
    return res


@app.get("/api/staff/flash-sales", dependencies=[Depends(require_admin_access)])
async def staff_list_flash_sales_api(status: int | None = Query(default=None), page_size: int = Query(default=20, ge=1, le=50)) -> dict[str, Any]:
    return await adapter.list_flash_sales(status=status, page_size=page_size)


@app.post("/api/staff/flash-sales", dependencies=[Depends(require_admin_access)])
async def staff_create_flash_sale_api(req: StaffFlashSaleCreateRequest) -> dict[str, Any]:
    p = req.payload or {}
    pid = str(p.get("product_id") or "").strip()
    skus = p.get("limited_discount_skus") or []
    if pid and isinstance(skus, list):
        mres = margin_guard.check_skus_patch(pid, skus)
        if mres.get("blocked"):
            raise HTTPException(status_code=400, detail=mres)
    res = await adapter.create_flash_sale(p)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "创建限时抢购失败"))
    return res


@app.post("/api/staff/flash-sales/{task_id}/stop", dependencies=[Depends(require_admin_access)])
async def staff_stop_flash_sale_api(task_id: str) -> dict[str, Any]:
    res = await adapter.stop_flash_sale(task_id)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "停止限时抢购失败"))
    return res


@app.get("/api/staff/orders/pending", dependencies=[Depends(require_admin_access)])
async def staff_list_pending_orders_api(status: int = Query(default=20), days: int = Query(default=7, ge=1, le=7)) -> dict[str, Any]:
    return await adapter.list_merchant_orders(status=status, days=days)


@app.post("/api/staff/orders/{order_id}/ship", dependencies=[Depends(require_admin_access)])
async def staff_ship_order_api(order_id: str, req: StaffShipOrderRequest) -> dict[str, Any]:
    res = await adapter.ship_order(
        order_id,
        deliver_type=req.deliver_type,
        delivery_id=req.delivery_id,
        waybill_id=req.waybill_id,
        product_infos=req.product_infos,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "订单发货失败"))
    return res


@app.post("/api/staff/orders/{order_id}/note", dependencies=[Depends(require_admin_access)])
async def staff_update_order_note_api(order_id: str, req: StaffOrderNoteRequest) -> dict[str, Any]:
    res = await adapter.update_order_merchant_notes(order_id, req.merchant_notes, tag_color=req.tag_color)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "更新订单备注失败"))
    return res


@app.post("/api/staff/ops/patrol", dependencies=[Depends(require_admin_access)])
async def staff_run_ops_patrol_api(req: StaffOpsPatrolRequest | None = Body(default=None)) -> dict[str, Any]:
    notify = bool(req.notify) if req else False
    return await ops_scheduler.run_ops_patrol(notify=notify)


class StaffPatrolMuteRequest(BaseModel):
    product_id: str = Field(..., min_length=1, max_length=64)
    reason: str = Field(default="", max_length=200)


@app.get("/api/staff/ops/muted-alerts", dependencies=[Depends(require_admin_access)])
async def staff_list_muted_alerts_api() -> dict[str, Any]:
    muted = OpsScheduler.get_muted_patrol_products(storage)
    return {"status": "ok", "count": len(muted), "muted": list(muted.values())}


@app.post("/api/staff/ops/muted-alerts", dependencies=[Depends(require_admin_access)])
async def staff_mute_alert_api(req: StaffPatrolMuteRequest) -> dict[str, Any]:
    res = OpsScheduler.mute_patrol_product(storage, req.product_id, req.reason)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "静音预警失败"))
    return {"status": "ok", **res}


@app.delete("/api/staff/ops/muted-alerts/{product_id}", dependencies=[Depends(require_admin_access)])
async def staff_unmute_alert_api(product_id: str) -> dict[str, Any]:
    res = OpsScheduler.unmute_patrol_product(storage, product_id)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "恢复预警失败"))
    return {"status": "ok", **res}


class StaffAlertPolicyUpdateRequest(BaseModel):
    reset: bool = False
    patrol_notify_enabled: bool | None = None
    patrol_cooldown_hours: float | None = Field(default=None, ge=1.0, le=168.0)
    urgent_only: bool | None = None
    daily_brief_enabled: bool | None = None
    quiet_hours_start: str | None = None
    quiet_hours_end: str | None = None


@app.get("/api/staff/ops/alert-policy", dependencies=[Depends(require_admin_access)])
async def staff_get_alert_policy_api() -> dict[str, Any]:
    return {"status": "ok", "policy": OpsScheduler.get_alert_policy(storage)}


@app.post("/api/staff/ops/alert-policy", dependencies=[Depends(require_admin_access)])
async def staff_update_alert_policy_api(req: StaffAlertPolicyUpdateRequest) -> dict[str, Any]:
    if req.reset:
        res = OpsScheduler.reset_alert_policy(storage)
    else:
        patch = {
            k: v
            for k, v in req.model_dump(exclude={"reset"}).items()
            if v is not None
        }
        res = OpsScheduler.update_alert_policy(storage, patch)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("errmsg") or "更新告警策略失败"))
    return {"status": "ok", **res}


# ---- v1.0.0 BI 经营大脑、罗盘数据、资金与只读 SQL API ----


class StaffBiSqlRequest(BaseModel):
    sql: str = Field(..., min_length=6, max_length=1000)


@app.get("/api/staff/bi/brief", dependencies=[Depends(require_admin_access)])
async def staff_bi_brief_api(
    ds: str = Query(default=""),
    days: int = Query(default=7, ge=1, le=30),
    push_feishu: bool = Query(default=False),
) -> dict[str, Any]:
    res = await build_daily_ops_brief(
        storage,
        adapter,
        ds=ds,
        days=days,
        low_stock_threshold=settings.low_stock_threshold,
        unshipped_alert_hours=settings.unshipped_alert_hours,
    )
    if push_feishu and res.get("brief_markdown"):
        await notifier.notify_ops_event(
            kind="ops_info",
            title=f"微信小店经营简报 · {res.get('ds') or '最新'}",
            body=res["brief_markdown"],
            extra={"ds": res.get("ds", "")},
        )
        res["pushed_feishu"] = True
    return res


@app.get("/api/staff/bi/compass", dependencies=[Depends(require_admin_access)])
async def staff_bi_compass_api(
    ds: str = Query(default=""),
    product_id: str = Query(default=""),
    limit: int = Query(default=15, ge=1, le=50),
) -> dict[str, Any]:
    if product_id.strip():
        return await adapter.get_compass_product_data(product_id.strip(), ds=ds)
    overall = await adapter.get_compass_shop_overall(ds=ds)
    plist = await adapter.get_compass_product_list(ds=ds, limit=limit)
    return {"ok": True, "overall": overall, "product_list": plist}


@app.get("/api/staff/bi/funds", dependencies=[Depends(require_admin_access)])
async def staff_bi_funds_api(days: int = Query(default=7, ge=1, le=90)) -> dict[str, Any]:
    bal = await adapter.get_funds_balance()
    flows = await adapter.get_funds_flow_list(days=days, page_size=15)
    return {"ok": True, "balance": bal, "flows": flows}


@app.get("/api/staff/bi/diagnosis", dependencies=[Depends(require_admin_access)])
async def staff_bi_diagnosis_api(ds: str = Query(default="")) -> dict[str, Any]:
    return await diagnose_store_health(
        storage,
        adapter,
        ds=ds,
        min_margin_pct=settings.default_min_margin_pct,
        low_stock_threshold=settings.low_stock_threshold,
    )


@app.post("/api/staff/bi/sql", dependencies=[Depends(require_admin_access)])
async def staff_bi_sql_api(req: StaffBiSqlRequest) -> dict[str, Any]:
    try:
        return ReadOnlyBiSqlSandbox.execute(storage.db_path, req.sql)
    except BiSqlSandboxError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
