import asyncio
import hmac
import json
import time
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.agent import ALLOWED_MEMORY_SLOTS, CardPayload, LangGraphEcomAgent
from src.agent.sandbox import redact_pii_obj, redact_pii_text
from src.channels.base import ChannelAdapter
from src.channels.mock_shop import MockShopAdapter
from src.channels.wechat_crypto import WeChatCrypto, WeChatCryptoError
from src.channels.wechat_shop import WeChatShopAdapter
from src.config import BASE_DIR, settings
from src.notifier import StaffNotifier
from src.orchestrator import SessionOrchestrator
from src.rag import GeminiEmbeddingProvider, LocalKnowledgeRAG
from src.storage import (
    STATE_AI_ACTIVE,
    STATE_HUMAN_HANDOFF,
    STATE_WAITING_APPROVAL,
    Storage,
    now_iso,
)

storage = Storage(settings.db_path)
embedding_provider = (
    GeminiEmbeddingProvider(
        api_key=settings.gemini_api_key,
        model=settings.gemini_embedding_model,
        output_dimensionality=settings.gemini_embedding_dims,
        base_url=settings.gemini_base_url,
        proxy_url=settings.gemini_proxy_url,
    )
    if settings.gemini_api_key
    else None
)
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
notifier = StaffNotifier(
    enable_local_os_notify=settings.enable_local_os_notify,
    alert_webhook_url=settings.alert_webhook_url,
)
agent = LangGraphEcomAgent(
    adapter,
    settings=settings,
    rag=rag,
    budget_checker=_is_daily_budget_exceeded,
)
orchestrator = SessionOrchestrator(
    storage=storage,
    adapter=adapter,
    agent=agent,
    notifier=notifier,
    debounce_seconds=settings.debounce_seconds,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await agent.startup()
    try:
        yield
    finally:
        await agent.shutdown()


app = FastAPI(
    title="微信小店智能客服 Agent (LangGraph v1.x)",
    version="0.4.0",
    lifespan=lifespan,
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
MAX_WEBHOOK_BODY_BYTES = 1024 * 1024  # 1 MiB
_LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def _extract_admin_token(request: Request) -> str:
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    hdr = (request.headers.get("x-admin-token") or "").strip()
    if hdr:
        return hdr
    return (request.query_params.get("token") or "").strip()


def require_admin_access(request: Request) -> None:
    """
    保护管理台、买家模拟器、审批与排错接口：
    - 本机直连（127.0.0.1 / ::1 且无反向代理/隧道转发头）免鉴权，保持本地开发零摩擦；
    - 经由公网隧道（如 cpolar/ngrok/nginx）或非本机来源访问时：
      - 若未配置 ADMIN_ACCESS_TOKEN -> 一律 403 拒绝（仅保留 /webhook/wechat 对外开放）；
      - 若已配置 ADMIN_ACCESS_TOKEN -> 必须通过 Bearer / X-Admin-Token / ?token= 恒定时间验签。
    """
    client_host = (request.client.host if request.client else "") or ""
    has_proxy_headers = any(
        bool(request.headers.get(h))
        for h in ("x-forwarded-for", "x-forwarded-host", "x-real-ip", "forwarded")
    )
    if client_host in _LOCAL_HOSTS and not has_proxy_headers:
        return

    configured_token = settings.admin_access_token
    if not configured_token:
        raise HTTPException(
            status_code=403,
            detail="管理台与内部 API 仅限本机访问；如需公网远程访问请在 .env 中配置 ADMIN_ACCESS_TOKEN",
        )
    provided = _extract_admin_token(request)
    if not provided or not hmac.compare_digest(provided, configured_token):
        raise HTTPException(
            status_code=401,
            detail="未授权访问：缺少或无效的 ADMIN_ACCESS_TOKEN",
        )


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


# ---------------- Public & Webhook Endpoints ----------------


@app.get("/", response_class=HTMLResponse, dependencies=[Depends(require_admin_access)])
async def home() -> str:
    return INDEX_HTML_PATH.read_text(encoding="utf-8")


@app.get("/health", dependencies=[Depends(require_admin_access)])
async def health() -> dict[str, Any]:
    tools_desc = agent.registry.describe_extensions()
    return {
        "status": "ok",
        "service": "ecom-agent-demo",
        "version": "0.4.0",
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
