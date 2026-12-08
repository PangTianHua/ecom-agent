import asyncio
import json
import time
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from src.agent import EcomAgent
from src.channels.base import ChannelAdapter
from src.channels.mock_shop import MockShopAdapter
from src.channels.wechat_crypto import WeChatCrypto, WeChatCryptoError
from src.channels.wechat_shop import WeChatShopAdapter
from src.config import BASE_DIR, settings
from src.orchestrator import SessionOrchestrator
from src.rag import LocalKnowledgeRAG
from src.storage import (
    STATE_AI_ACTIVE,
    STATE_HUMAN_HANDOFF,
    STATE_WAITING_APPROVAL,
    Storage,
    now_iso,
)

app = FastAPI(title="微信小店智能客服 Agent (Phase 2)", version="0.3.0")

storage = Storage(settings.db_path)
rag = LocalKnowledgeRAG(settings.data_dir / "knowledge_base.json")


def _build_adapter() -> ChannelAdapter:
    if settings.is_wechat_live:
        return WeChatShopAdapter(settings.wechat_app_id, settings.wechat_app_secret)
    return MockShopAdapter()


adapter = _build_adapter()
agent = EcomAgent(adapter, settings=settings, rag=rag)
orchestrator = SessionOrchestrator(
    storage=storage,
    adapter=adapter,
    agent=agent,
    debounce_seconds=settings.debounce_seconds,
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


def _check_rate_limit(client_ip: str) -> None:
    now = time.time()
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


def _extract_wechat_kf_event(data: dict[str, Any]) -> tuple[str, str, str, str]:
    """
    提取微信小店事件类型与买家客服消息内容（兼容 commkf_send_msg_to_kf 顶层及嵌套结构）。
    支持：text、voice（语音转文字 translated_msg）、product_share、order_share、image。
    返回: (event_name, buyer_openid, text_content, msg_id)
    """
    event = str(data.get("Event") or data.get("event") or "")
    msg_type = str(data.get("msg_type") or data.get("MsgType") or data.get("msgtype") or "")

    # 微信小店部分回调字段可能位于顶层，也可能嵌套在 kf_msg / msg_info / msg 中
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
    elif isinstance(src.get("product_share"), dict) or isinstance(data.get("product_share"), dict):
        ps = src.get("product_share") if isinstance(src.get("product_share"), dict) else data.get("product_share")
        pid = (ps or {}).get("product_id", "")
        text = f"[买家分享了商品卡片，商品ID: {pid}] 请帮我介绍一下这个商品的价格和库存。"
    elif isinstance(src.get("order_share"), dict) or isinstance(data.get("order_share"), dict):
        os_obj = src.get("order_share") if isinstance(src.get("order_share"), dict) else data.get("order_share")
        oid = (os_obj or {}).get("order_id", "")
        text = f"[买家分享了订单卡片，订单号: {oid}] 请帮我查一下这笔订单的状态。"
    elif msg_type == "image" or isinstance(src.get("image"), dict) or isinstance(data.get("image"), dict):
        text = "[买家发送了一张图片，请用文字简要说明您遇到的问题或直接回复转人工]"

    event_label = event or msg_type or "unknown"
    return event_label, buyer_id, text.strip(), msg_id


# ---------------- Request Models ----------------


class BuyerSendRequest(BaseModel):
    buyer_id: str = "buyer_demo_001"
    message: str
    bypass_debounce: bool = False


class StaffReplyRequest(BaseModel):
    message: str
    auto_pause_ai: bool = True


class StaffStateRequest(BaseModel):
    state: str
    reason: str = ""
    notify_buyer: bool = True


class ApprovalDecisionRequest(BaseModel):
    decision: str  # APPROVE | REJECT
    note: str = ""


class StaffRemarkRequest(BaseModel):
    remark: str = ""
    note: str = ""


# ---------------- Public & Webhook Endpoints ----------------


@app.get("/", response_class=HTMLResponse)
async def home() -> str:
    return INDEX_HTML_PATH.read_text(encoding="utf-8")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "ecom-agent-demo",
        "phase": "Phase 2",
        "channel_mode": adapter.mode_name,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "llm_configured": agent.llm_enabled,
        "rag_docs": len(rag.load_docs()),
        "debounce_seconds": settings.debounce_seconds,
        "port": settings.port,
        "time": now_iso(),
    }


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
    msg_signature: str = Query(default=""),
    timestamp: str = Query(default=""),
    nonce: str = Query(default=""),
) -> str:
    """
    微信小店消息推送回调（POST）：
    1. 支持安全模式 AES-256-CBC 验签与解密
    2. 按 Event 字段分流（只将客服消息交由会话编排器）
    3. 后台异步处理，主线程 5 秒内极速返回 "success"
    """
    client_ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "unknown")
    raw_body = (await request.body()).decode("utf-8", errors="replace")

    try:
        envelope = _parse_payload(raw_body)
    except Exception as exc:
        storage.add_event("webhook_parse_error", client_ip, {"error": str(exc), "raw": raw_body[:300]})
        return "success"

    # 若包含 Encrypt 字段，走微信安全模式验签与 AES 解密
    encrypted = envelope.get("Encrypt") or envelope.get("encrypt")
    if encrypted:
        if not wechat_crypto:
            storage.add_event("webhook_crypto_missing", client_ip, {"hint": "收到密文但未配置 WECHAT_TOKEN / AES_KEY"})
            raise HTTPException(status_code=500, detail="WeChat crypto is not configured")
        try:
            if msg_signature and not wechat_crypto.verify_msg_signature(
                msg_signature, timestamp, nonce, str(encrypted)
            ):
                storage.add_event("webhook_msg_sig_failed", client_ip, {"msg_signature": msg_signature})
                raise HTTPException(status_code=403, detail="Invalid WeChat msg_signature")
            decrypted_text = wechat_crypto.decrypt(str(encrypted))
            payload = _parse_payload(decrypted_text)
        except WeChatCryptoError as exc:
            storage.add_event("webhook_decrypt_error", client_ip, {"error": str(exc)})
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        payload = envelope

    event_name, buyer_id, text, msg_id = _extract_wechat_kf_event(payload)
    event_detail: dict[str, Any] = {
        "event": event_name,
        "buyer_id": buyer_id,
        "msg_id": msg_id,
        "has_text": bool(text),
        "keys": list(payload.keys())[:20],
    }
    if event_name == "commkf_send_msg_to_kf":
        # 保留自研客服回调的原始脱敏结构快照，便于核对字段格式
        event_detail["raw_preview"] = json.dumps(payload, ensure_ascii=False)[:600]
    storage.add_event("webhook_received", client_ip, event_detail)

    # EventDispatcher 分流：仅处理客服消息事件，订单/售后系统通知只落审计日志不送大模型
    is_kf_event = event_name in ("commkf_send_msg_to_kf", "text", "kf_msg_or_event") or bool(text)
    if is_kf_event and buyer_id and text:
        asyncio.create_task(
            orchestrator.handle_incoming_buyer_message(
                buyer_id=buyer_id,
                text=text,
                channel="wechat",
                msg_id=msg_id,
            )
        )

    return "success"


# ---------------- Buyer Simulator & Staff Workbench APIs ----------------


@app.post("/api/buyer/send")
async def buyer_send(payload: BuyerSendRequest, request: Request) -> dict[str, Any]:
    client_ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "unknown")
    _check_rate_limit(client_ip)
    text = payload.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="消息不能为空")

    res = await orchestrator.handle_incoming_buyer_message(
        buyer_id=payload.buyer_id.strip() or "buyer_demo_001",
        text=text,
        channel="web_sim",
        bypass_debounce=payload.bypass_debounce,
    )
    return res


@app.get("/api/staff/sessions")
async def staff_list_sessions() -> dict[str, Any]:
    return {
        "channel_mode": adapter.mode_name,
        "llm_model": settings.llm_model if agent.llm_enabled else "rule_fallback",
        "llm_configured": agent.llm_enabled,
        "debounce_seconds": settings.debounce_seconds,
        "sessions": storage.list_sessions(),
        "pending_approvals": storage.list_approvals(status="PENDING"),
        "all_approvals": storage.list_approvals(),
    }


@app.get("/api/staff/sessions/{buyer_id}/messages")
async def staff_get_messages(buyer_id: str) -> dict[str, Any]:
    session = storage.ensure_session(buyer_id)
    return {
        "session": session,
        "messages": storage.list_messages(buyer_id, limit=100),
    }


@app.post("/api/staff/sessions/{buyer_id}/reply")
async def staff_reply(buyer_id: str, payload: StaffReplyRequest) -> dict[str, Any]:
    text = payload.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="回复内容不能为空")
    msg = await orchestrator.staff_reply(buyer_id, text, auto_pause_ai=payload.auto_pause_ai)
    session = storage.get_session(buyer_id)
    return {"status": "ok", "message": msg, "session": session}


@app.post("/api/staff/sessions/{buyer_id}/state")
async def staff_set_state(buyer_id: str, payload: StaffStateRequest) -> dict[str, Any]:
    if payload.state not in (STATE_AI_ACTIVE, STATE_HUMAN_HANDOFF, STATE_WAITING_APPROVAL):
        raise HTTPException(status_code=400, detail=f"非法会话状态: {payload.state}")
    session = await orchestrator.staff_set_state(
        buyer_id, payload.state, payload.reason, notify_buyer=payload.notify_buyer
    )
    return {"status": "ok", "session": session}


@app.post("/api/staff/sessions/{buyer_id}/reset")
async def staff_reset_session(buyer_id: str) -> dict[str, Any]:
    """一键清空指定买家的历史对话和审批单，模拟全新客户重新对话"""
    res = orchestrator.reset_session(buyer_id)
    return {"status": "ok", **res}


@app.post("/api/staff/sessions/{buyer_id}/remark")
async def staff_update_remark(buyer_id: str, payload: StaffRemarkRequest) -> dict[str, Any]:
    """设置/修改客户备注名与备注信息"""
    session = storage.update_session_remark(buyer_id, payload.remark, payload.note)
    storage.add_event(
        "session_remark_updated",
        buyer_id,
        {"remark": session.get("remark", ""), "note": session.get("note", "")},
    )
    return {"status": "ok", "session": session}


@app.post("/api/staff/approvals/{approval_id}/decide")
async def staff_decide_approval(approval_id: int, payload: ApprovalDecisionRequest) -> dict[str, Any]:
    decision = payload.decision.upper()
    if decision not in ("APPROVE", "REJECT"):
        raise HTTPException(status_code=400, detail="decision 仅支持 APPROVE 或 REJECT")
    try:
        updated = await orchestrator.staff_decide_approval(approval_id, decision, payload.note)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "approval": updated}


@app.get("/api/events")
async def api_events() -> dict[str, Any]:
    return {"events": storage.list_events(limit=40)}
