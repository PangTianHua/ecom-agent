from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import threading
import time
from collections import deque
from typing import Any, Callable

import httpx

from src.feishu_formatter import build_feishu_reply_payload, strip_markdown_to_plain
from src.storage import STATE_AI_ACTIVE, STATE_HUMAN_HANDOFF, STATE_WAITING_APPROVAL, Storage

logger = logging.getLogger("feishu_bot")


def infer_receive_id_type(receive_id: str) -> str:
    rid = (receive_id or "").strip()
    if rid.startswith("ou_"):
        return "open_id"
    if rid.startswith("oc_"):
        return "chat_id"
    if rid.startswith("on_"):
        return "union_id"
    if "@" in rid:
        return "email"
    return "open_id"


def mask_feishu_id(rid: str) -> str:
    if not rid:
        return ""
    if len(rid) <= 10:
        return rid
    return f"{rid[:6]}…{rid[-4:]}"


class FeishuAppBot:
    """
    飞书开放平台自研应用机器人（App ID + App Secret）：
    1. 无需建群、无需公网回调 URL，基于官方 WebSocket 长连接（lark-oapi）实时收消息；
    2. 管理员在飞书私聊机器人发任意消息或「绑定」，自动持久化保存 open_id（SQLite kv_settings）；
    3. 大额退款待审批 / 买家转人工时，直接私聊推送红/橙色交互式卡片到手机飞书；
    4. 管理员可直接回复「状态」「同意 #1」「拒绝 #1 原因」「转人工 #1」远程完成审批。
    """

    BASE_URL = "https://open.feishu.cn/open-apis"

    def __init__(
        self,
        *,
        app_id: str,
        app_secret: str,
        storage: Storage,
        default_receive_id: str = "",
        approval_executor: Callable[[int, str, str], Any] | None = None,
        reply_executor: Callable[..., Any] | None = None,
        state_executor: Callable[..., Any] | None = None,
        staff_ops_executor: Callable[..., Any] | None = None,
        staff_image_executor: Callable[[bytes, str, str], Any] | None = None,
        staff_image_triage_executor: Callable[[bytes, str, str], Any] | None = None,
        staff_compact_executor: Callable[[str], Any] | None = None,
        staff_reset_executor: Callable[[str, bool], Any] | None = None,
    ) -> None:
        self.app_id = app_id.strip()
        self.app_secret = app_secret.strip()
        self.storage = storage
        self.default_receive_id = default_receive_id.strip()
        self._approval_executor = approval_executor
        self._reply_executor = reply_executor
        self._state_executor = state_executor
        self._staff_ops_executor = staff_ops_executor
        self._staff_image_executor = staff_image_executor
        self._staff_image_triage_executor = staff_image_triage_executor
        self._staff_compact_executor = staff_compact_executor
        self._staff_reset_executor = staff_reset_executor

        self._token: str = ""
        self._token_expire_at: float = 0.0
        self._token_lock = threading.Lock()
        self._bot_name: str = ""
        self._ws_connected: bool = False
        self._ws_error: str = ""
        self._ws_reconnects: int = 0
        self._stop_event = threading.Event()
        self._ws_thread: threading.Thread | None = None
        self._main_loop: asyncio.AbstractEventLoop | None = None
        self._seen_msg_ids: deque[str] = deque(maxlen=200)
        self._client: httpx.AsyncClient | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.app_id and self.app_secret)

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=8.0)
        return self._client

    def get_receive_target(self) -> tuple[str, str]:
        """返回 (receive_id, receive_id_type)，优先 .env 显式配置，其次 SQLite 自动绑定值"""
        if self.default_receive_id:
            return self.default_receive_id, infer_receive_id_type(self.default_receive_id)
        saved_id = self.storage.get_setting("feishu_receive_id", "").strip()
        if saved_id:
            saved_type = self.storage.get_setting("feishu_receive_id_type", "").strip()
            return saved_id, saved_type or infer_receive_id_type(saved_id)
        return "", ""

    def bind_target(self, receive_id: str, receive_id_type: str = "") -> tuple[str, str]:
        rid = receive_id.strip()
        rtype = (receive_id_type or infer_receive_id_type(rid)).strip()
        self.storage.set_setting("feishu_receive_id", rid)
        self.storage.set_setting("feishu_receive_id_type", rtype)
        self.storage.add_event(
            "feishu_target_bound",
            "feishu_bot",
            {"receive_id_masked": mask_feishu_id(rid), "receive_id_type": rtype},
        )
        return rid, rtype

    def get_status(self) -> dict[str, Any]:
        rid, rtype = self.get_receive_target()
        return {
            "enabled": self.enabled,
            "app_id_masked": mask_feishu_id(self.app_id) if self.app_id else "",
            "bot_name": self._bot_name,
            "bound": bool(rid),
            "receive_id_masked": mask_feishu_id(rid),
            "receive_id_type": rtype,
            "ws_connected": self._ws_connected,
            "ws_error": self._ws_error,
            "ws_reconnects": self._ws_reconnects,
        }

    def _get_token_sync(self) -> str:
        now = time.time()
        with self._token_lock:
            if self._token and now < self._token_expire_at - 120:
                return self._token
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(
                f"{self.BASE_URL}/auth/v3/tenant_access_token/internal",
                json={"app_id": self.app_id, "app_secret": self.app_secret},
            )
            data = resp.json()
            if data.get("code") != 0 or not data.get("tenant_access_token"):
                raise RuntimeError(f"获取飞书 tenant_access_token 失败: {data.get('msg') or resp.status_code}")
            tok = str(data["tenant_access_token"])
            expire = int(data.get("expire", 7200) or 7200)
        with self._token_lock:
            self._token = tok
            self._token_expire_at = time.time() + expire
        return tok

    async def get_tenant_access_token(self) -> str:
        now = time.time()
        with self._token_lock:
            if self._token and now < self._token_expire_at - 120:
                return self._token
        client = self._get_async_client()
        resp = await client.post(
            f"{self.BASE_URL}/auth/v3/tenant_access_token/internal",
            json={"app_id": self.app_id, "app_secret": self.app_secret},
        )
        data = resp.json()
        if data.get("code") != 0 or not data.get("tenant_access_token"):
            raise RuntimeError(f"获取飞书 tenant_access_token 失败: {data.get('msg') or resp.status_code}")
        tok = str(data["tenant_access_token"])
        expire = int(data.get("expire", 7200) or 7200)
        with self._token_lock:
            self._token = tok
            self._token_expire_at = time.time() + expire
        return tok

    async def refresh_bot_info(self) -> str:
        if not self.enabled:
            return ""
        try:
            tok = await self.get_tenant_access_token()
            client = self._get_async_client()
            resp = await client.get(f"{self.BASE_URL}/bot/v3/info", headers={"Authorization": f"Bearer {tok}"})
            data = resp.json()
            if data.get("code") == 0:
                self._bot_name = str((data.get("bot") or {}).get("app_name") or "")
        except Exception:
            pass
        return self._bot_name

    async def _discover_first_chat_id(self) -> str:
        """若尚未私聊绑定 open_id，尝试自动发现机器人已加入的第一个群聊 chat_id"""
        try:
            tok = await self.get_tenant_access_token()
            client = self._get_async_client()
            resp = await client.get(f"{self.BASE_URL}/im/v1/chats?page_size=5", headers={"Authorization": f"Bearer {tok}"})
            data = resp.json()
            items = (data.get("data") or {}).get("items") or []
            if items and items[0].get("chat_id"):
                cid = str(items[0]["chat_id"])
                self.bind_target(cid, "chat_id")
                return cid
        except Exception:
            pass
        return ""

    @staticmethod
    def build_card_content(
        *,
        kind: str,
        title: str,
        body: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        extra = extra or {}
        emoji_map = {
            "approval": "💰",
            "handoff": "🙋",
            "buyer_msg": "💬",
            "bind": "✅",
            "ops_ok": "✅",
            "ops_alert": "🚨",
            "ops_info": "📢",
        }
        template_map = {
            "approval": "red",
            "ops_alert": "red",
            "handoff": "orange",
            "buyer_msg": "turquoise",
            "bind": "green",
            "ops_ok": "green",
            "ops_info": "blue",
        }
        emoji = emoji_map.get(kind, "🔔")
        template = template_map.get(kind, "blue")
        lines = [body]
        if extra.get("amount"):
            lines.append(f"**涉及金额**：¥{float(extra['amount']):.2f}")
        if extra.get("approval_id"):
            aid = extra["approval_id"]
            lines.append(f"**审批工单**：`#{aid}`")
            lines.append("---")
            lines.append(f"💡 可直接回复：`同意 #{aid}` ｜ `拒绝 #{aid} 原因` ｜ `转人工 #{aid}`")
        elif kind in ("handoff", "buyer_msg") and extra.get("buyer_id"):
            lines.append("---")
            lines.append("💡 **直接引用/回复本卡片打字**即可直达微信买家；发 `回复 内容` 发给当前会话，发 `恢复AI` 交还 AI 托管。")
        return {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"{emoji} {title}"},
                "template": template,
            },
            "elements": [
                {"tag": "markdown", "content": "\n".join(lines)},
            ],
        }

    async def send_alert_card(
        self,
        *,
        kind: str,
        title: str,
        body: str,
        extra: dict[str, Any] | None = None,
        receive_id: str = "",
        receive_id_type: str = "",
    ) -> tuple[bool, int, str]:
        if not self.enabled:
            return False, 0, "未配置 FEISHU_APP_ID / FEISHU_APP_SECRET"

        rid, rtype = (receive_id, receive_id_type or infer_receive_id_type(receive_id)) if receive_id else self.get_receive_target()
        if not rid:
            discovered = await self._discover_first_chat_id()
            if discovered:
                rid, rtype = discovered, "chat_id"
            else:
                bot_hint = f"「{self._bot_name}」" if self._bot_name else "您的飞书机器人"
                return False, 0, f"尚未绑定接收人：请在飞书搜索 {bot_hint} 私聊发一句「绑定」即可自动完成绑定"

        try:
            tok = await self.get_tenant_access_token()
            card = self.build_card_content(kind=kind, title=title, body=body, extra=extra)
            client = self._get_async_client()
            resp = await client.post(
                f"{self.BASE_URL}/im/v1/messages",
                params={"receive_id_type": rtype},
                headers={"Authorization": f"Bearer {tok}"},
                json={
                    "receive_id": rid,
                    "msg_type": "interactive",
                    "content": json.dumps(card, ensure_ascii=False),
                },
            )
            data = resp.json()
            if resp.status_code == 200 and data.get("code") == 0:
                buyer_id = str((extra or {}).get("buyer_id") or "").strip()
                sent_mid = str(((data.get("data") or {}).get("message_id")) or "").strip()
                if buyer_id:
                    if sent_mid:
                        self.storage.link_feishu_message(sent_mid, buyer_id)
                    if kind in ("handoff", "buyer_msg"):
                        self.storage.set_setting("feishu_active_buyer_id", buyer_id)
                if kind in ("ops_alert", "ops_ok", "ops_info"):
                    try:
                        self.storage.add_feishu_ops_alert(sent_mid, kind, title, body, extra)
                    except Exception as exc:
                        logger.warning("Persist feishu ops alert failed: %s", exc)
                return True, 200, ""
            return False, resp.status_code, f"code={data.get('code')} {data.get('msg') or resp.text[:160]}"
        except Exception as exc:
            return False, 0, str(exc)[:180]

    async def send_formatted_reply(
        self,
        markdown_text: str,
        *,
        receive_id: str,
        receive_id_type: str,
        force_card_title: str = "",
        template: str = "blue",
    ) -> tuple[bool, int, str]:
        """
        自适应发送飞书原生格式回复（彻底解决飞书普通消息不渲染 Markdown 的问题）：
        - 含表格 -> Card JSON 2.0 原生 table 组件
        - 含加粗/标题/链接/列表 -> post 富文本
        - 简单文本 -> text 纯文本
        - 若 post/card 偶发被 API 拒绝，自动降级为清洗后的纯文本保底。
        """
        if not self.enabled:
            return False, 0, "未配置 FEISHU_APP_ID / FEISHU_APP_SECRET"
        msg_type, content_obj = build_feishu_reply_payload(
            markdown_text,
            force_card_title=force_card_title,
            template=template,
        )
        try:
            tok = await self.get_tenant_access_token()
            client = self._get_async_client()
            resp = await client.post(
                f"{self.BASE_URL}/im/v1/messages",
                params={"receive_id_type": receive_id_type},
                headers={"Authorization": f"Bearer {tok}"},
                json={
                    "receive_id": receive_id,
                    "msg_type": msg_type,
                    "content": json.dumps(content_obj, ensure_ascii=False),
                },
            )
            data = resp.json()
            if resp.status_code == 200 and data.get("code") == 0:
                return True, 200, ""
            # 若富文本/Card 2.0 发送失败，降级发干净纯文本保底
            if msg_type != "text":
                plain = strip_markdown_to_plain(markdown_text)
                resp2 = await client.post(
                    f"{self.BASE_URL}/im/v1/messages",
                    params={"receive_id_type": receive_id_type},
                    headers={"Authorization": f"Bearer {tok}"},
                    json={
                        "receive_id": receive_id,
                        "msg_type": "text",
                        "content": json.dumps({"text": plain}, ensure_ascii=False),
                    },
                )
                d2 = resp2.json()
                if resp2.status_code == 200 and d2.get("code") == 0:
                    return True, 200, ""
                return False, resp2.status_code, str(d2.get("msg") or resp2.text[:160])
            return False, resp.status_code, str(data.get("msg") or resp.text[:160])
        except Exception as exc:
            return False, 0, str(exc)[:180]

    def _send_text_sync(self, *, receive_id: str, receive_id_type: str, text: str) -> None:
        try:
            tok = self._get_token_sync()
            with httpx.Client(timeout=8.0) as client:
                client.post(
                    f"{self.BASE_URL}/im/v1/messages",
                    params={"receive_id_type": receive_id_type},
                    headers={"Authorization": f"Bearer {tok}"},
                    json={
                        "receive_id": receive_id,
                        "msg_type": "text",
                        "content": json.dumps({"text": text}, ensure_ascii=False),
                    },
                )
        except Exception as exc:
            logger.warning("Feishu sync text reply failed: %s", exc)

    def _send_card_sync(
        self,
        *,
        receive_id: str,
        receive_id_type: str,
        kind: str,
        title: str,
        body: str,
        extra: dict[str, Any] | None = None,
        link_buyer_id: str = "",
    ) -> None:
        try:
            tok = self._get_token_sync()
            card = self.build_card_content(kind=kind, title=title, body=body, extra=extra)
            with httpx.Client(timeout=8.0) as client:
                resp = client.post(
                    f"{self.BASE_URL}/im/v1/messages",
                    params={"receive_id_type": receive_id_type},
                    headers={"Authorization": f"Bearer {tok}"},
                    json={
                        "receive_id": receive_id,
                        "msg_type": "interactive",
                        "content": json.dumps(card, ensure_ascii=False),
                    },
                )
                if link_buyer_id and resp.status_code == 200:
                    sent_mid = str((((resp.json().get("data")) or {}).get("message_id")) or "").strip()
                    if sent_mid:
                        self.storage.link_feishu_message(sent_mid, link_buyer_id)
        except Exception as exc:
            logger.warning("Feishu sync reply failed: %s", exc)

    def _buyer_display_name(self, buyer_id: str) -> str:
        s = self.storage.get_session(buyer_id)
        if s and s.get("remark"):
            return f"{s['remark']} ({mask_feishu_id(buyer_id)})"
        return mask_feishu_id(buyer_id) or buyer_id

    def _active_handoff_sessions(self) -> list[dict[str, Any]]:
        return [s for s in self.storage.list_sessions() if s.get("state") == STATE_HUMAN_HANDOFF]

    def _format_ambiguous_handoff_body(self, handoffs: list[dict[str, Any]], action_hint: str) -> str:
        lines = [f"⚠️ 当前同时有 **{len(handoffs)} 位** 客户处于人工接管状态，为防串人误发，请明确指定对象：\n"]
        for s in handoffs[:6]:
            label = s.get("remark") or mask_feishu_id(s["buyer_id"])
            lines.append(f"• **{label}**（`{mask_feishu_id(s['buyer_id'])}`）")
        lines.append(f"\n💡 {action_hint}")
        return "\n".join(lines)

    def _resolve_active_handoff_buyer(self) -> str:
        """定位当前默认人工接管买家：优先最近活跃人工买家，其次唯一处于人工态的买家"""
        active_id = self.storage.get_setting("feishu_active_buyer_id", "").strip()
        if active_id:
            s = self.storage.get_session(active_id)
            if s and s.get("state") in (STATE_HUMAN_HANDOFF, STATE_WAITING_APPROVAL):
                return active_id
        handoffs = [s for s in self.storage.list_sessions() if s.get("state") == STATE_HUMAN_HANDOFF]
        if handoffs:
            return str(handoffs[0]["buyer_id"])
        if active_id and self.storage.get_session(active_id):
            return active_id
        return ""

    def _build_status_summary_md(self) -> str:
        pending = self.storage.list_approvals(status="PENDING")
        sessions = self.storage.list_sessions()
        handoffs = [s for s in sessions if s.get("state") == STATE_HUMAN_HANDOFF]
        waiting = [s for s in sessions if s.get("state") == STATE_WAITING_APPROVAL]
        drafts = self.storage.list_bookings(status="DRAFT", limit=5)

        lines = [
            f"- **待审批高危退款**：{len(pending)} 笔",
            f"- **待人工接管会话**：{len(handoffs)} 个（审批挂起 {len(waiting)} 个）",
            f"- **待确认上门预约单**：{len(drafts)} 笔",
        ]
        if handoffs:
            lines.append("\n**人工接管中会话：**")
            for s in handoffs[:5]:
                label = s.get("remark") or mask_feishu_id(s["buyer_id"])
                lines.append(f"• **{label}**（{s.get('handoff_reason') or '等待人工回复'}）")
            lines.append("💡 长按引用买家卡片直接打字，或发 `回复 内容` / `回复 客户名 内容` 直达微信买家；发 `恢复AI` 交还 AI 托管。")
        if pending:
            lines.append("\n**待审批明细：**")
            for a in pending[:5]:
                amt = float((a.get("payload") or {}).get("amount", 0) or 0)
                lines.append(f"• `#{a['id']}` ¥{amt:.2f} — {a.get('summary', '')[:60]}")
            lines.append("回复 `同意 #单号`、`拒绝 #单号 原因` 或 `转人工 #单号` 即可处理。")
        if drafts:
            lines.append("\n**待确认预约草稿：**")
            for b in drafts[:3]:
                lines.append(
                    f"• `预约#{b['id']}` {b.get('service_type')} {b.get('district')} {b.get('house_type')} {b.get('house_area')} {b.get('preferred_time')}"
                )
        return "\n".join(lines)

    def _execute_wechat_reply(
        self,
        *,
        buyer_id: str,
        text: str,
        reply_target: str,
        reply_type: str,
    ) -> None:
        if not self._reply_executor or not self._main_loop:
            self._send_card_sync(
                receive_id=reply_target,
                receive_id_type=reply_type,
                kind="handoff",
                title="微信小店客服 · 回复通道未就绪",
                body="后端回复执行器未初始化，请检查服务状态。",
            )
            return
        fut = asyncio.run_coroutine_threadsafe(
            self._reply_executor(buyer_id, text, auto_pause_ai=True),
            self._main_loop,
        )
        try:
            fut.result(timeout=15)
            self.storage.set_setting("feishu_active_buyer_id", buyer_id)
            label = self._buyer_display_name(buyer_id)
            self._send_card_sync(
                receive_id=reply_target,
                receive_id_type=reply_type,
                kind="bind",
                title=f"已发送给微信买家 · {label}",
                body=f"发送内容：{text[:300]}\n\n（已自动保持人工接管并同步写入 AI 记忆；继续引用本卡片可连发，发 `恢复AI` 交还 AI）",
                link_buyer_id=buyer_id,
            )
        except Exception as exc:
            self._send_card_sync(
                receive_id=reply_target,
                receive_id_type=reply_type,
                kind="handoff",
                title="微信小店客服 · 发送失败",
                body=f"未能发送给 {self._buyer_display_name(buyer_id)}：{exc}",
            )

    def _download_feishu_image_sync(self, message_id: str, image_key: str) -> bytes | None:
        """从飞书消息资源接口下载管理员发送的商品图片（限 10MB）"""
        if not message_id or not image_key:
            return None
        try:
            token = self._get_token_sync()
            with httpx.Client(timeout=20.0) as client:
                resp = client.get(
                    f"{self.BASE_URL}/im/v1/messages/{message_id}/resources/{image_key}",
                    params={"type": "image"},
                    headers={"Authorization": f"Bearer {token}"},
                )
                if resp.status_code != 200 or len(resp.content) > 10 * 1024 * 1024:
                    return None
                return resp.content
        except Exception as exc:
            logger.warning("Download Feishu image failed: %s", exc)
            return None

    def _handle_incoming_message(self, data: Any) -> None:
        """处理飞书长连接收到的单聊/群聊消息：自动绑定 + 传图/自然语言商品运营 + 引用直回微信买家 + 远程审批"""
        try:
            event = getattr(data, "event", None)
            if not event:
                return
            msg = getattr(event, "message", None)
            sender = getattr(event, "sender", None)
            sender_id = getattr(sender, "sender_id", None) if sender else None
            open_id = str(getattr(sender_id, "open_id", "") or "").strip()
            msg_id = str(getattr(msg, "message_id", "") or "").strip()
            msg_type = str(getattr(msg, "message_type", "") or "text").strip().lower()
            parent_id = str(getattr(msg, "parent_id", "") or "").strip()
            root_id = str(getattr(msg, "root_id", "") or "").strip()
            chat_id = str(getattr(msg, "chat_id", "") or "").strip()
            chat_type = str(getattr(msg, "chat_type", "") or "").strip()
            raw_content = str(getattr(msg, "content", "") or "")

            if not open_id:
                return
            if msg_id:
                if msg_id in self._seen_msg_ids:
                    return
                self._seen_msg_ids.append(msg_id)

            text = ""
            parsed: dict[str, Any] = {}
            try:
                parsed = json.loads(raw_content)
                text = str(parsed.get("text") or "").strip()
            except Exception:
                text = raw_content.strip()
            # 清理群聊 @机器人 占位符
            text = re.sub(r"@_user_\d+\s*", "", text).strip()

            reply_target = open_id if chat_type == "p2p" else (chat_id or open_id)
            reply_type = "open_id" if chat_type == "p2p" else ("chat_id" if chat_id else "open_id")

            bound_id, _ = self.get_receive_target()

            # 1. 首次发消息自动绑定管理员 open_id（优先单聊直推）
            if not bound_id:
                self.bind_target(open_id, "open_id")
                self._send_card_sync(
                    receive_id=reply_target,
                    receive_id_type=reply_type,
                    kind="bind",
                    title="微信小店客服 · 飞书绑定成功",
                    body=(
                        "已自动绑定您的飞书账号（单聊直推模式）！\n\n"
                        "后续有**大额退款待审批**或**买家转人工**时，将第一时间私聊推送卡片到您的手机。\n\n"
                        "常用操作：\n"
                        "• **直接发自然语言**（如 `查商品` / `下架 xxx` / `帮我上架一款蓝牙耳机`）— AI 商品运营助手\n"
                        "• **直接发送商品图片** — 自动上传微信图床并暂存（满 3 张即可一键发新品）\n"
                        "• **引用买家卡片直接打字** 或 `回复 内容` — 原样回复给微信买家\n"
                        "• `恢复AI` / `接管` / `状态` / `同意 #1` — 远程客服与审批管理"
                    ),
                )
                return

            # 安全隔离：已绑定后，仅允许绑定本人操作远程回复、审批与商品上下架
            if bound_id.startswith("ou_") and open_id != bound_id:
                self._send_card_sync(
                    receive_id=reply_target,
                    receive_id_type=reply_type,
                    kind="info",
                    title="微信小店客服 · 访问受限",
                    body="当前机器人已绑定指定管理员账号，您暂无操作权限。",
                )
                return

            # 1.5 管理员直接发图片：若启用智能分流则自动识别商品图 vs 审核/售后截图；否则直接上传商品图床
            if msg_type == "image" and (self._staff_image_triage_executor or self._staff_image_executor) and self._main_loop:
                image_key = str(parsed.get("image_key") or "").strip()
                img_bytes = self._download_feishu_image_sync(msg_id, image_key)
                if not img_bytes:
                    self._send_text_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        text="未能从飞书下载到原图（请确认图片小于 10MB 且应用已开启图片读取权限）。",
                    )
                    return
                if self._staff_image_triage_executor:
                    asyncio.run_coroutine_threadsafe(
                        self._run_staff_image_triage_async(
                            open_id=open_id,
                            img_bytes=img_bytes,
                            filename=f"feishu_{image_key[:10]}.jpg",
                            reply_target=reply_target,
                            reply_type=reply_type,
                        ),
                        self._main_loop,
                    )
                    return
                fut = asyncio.run_coroutine_threadsafe(
                    self._staff_image_executor(img_bytes, f"feishu_{image_key[:10]}.jpg", open_id),
                    self._main_loop,
                )
                try:
                    up = fut.result(timeout=35)
                    if up.get("ok"):
                        cnt = int(up.get("staged_count", 1))
                        ready_tip = (
                            "主图数量已达标（≥3 张），直接告诉我商品信息（名称/售价/库存等）即可一键发布上架！"
                            if cnt >= 3
                            else f"微信小店至少需要 3 张主图，还差 **{3 - cnt} 张**，请继续发送商品图。"
                        )
                        self._send_card_sync(
                            receive_id=reply_target,
                            receive_id_type=reply_type,
                            kind="bind",
                            title=f"商品图已入库微信图床（{cnt}/3+）",
                            body=f"图片尺寸：`{up.get('width')}x{up.get('height')}`\n\n{ready_tip}\n（发送 `清空暂存图` 可重传）",
                        )
                    else:
                        self._send_card_sync(
                            receive_id=reply_target,
                            receive_id_type=reply_type,
                            kind="handoff",
                            title="上传微信图床失败",
                            body=str(up.get("errmsg") or "未知错误"),
                        )
                except Exception as exc:
                    self._send_card_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        kind="handoff",
                        title="上传微信图床超时/异常",
                        body=f"执行异常：`{exc}`",
                    )
                return

            # 检查是否引用了某个买家卡片或运营预警卡片
            quoted_buyer_id = (
                self.storage.resolve_feishu_message_buyer(parent_id)
                or self.storage.resolve_feishu_message_buyer(root_id)
            )
            quoted_ops_alert = None
            if not quoted_buyer_id:
                quoted_ops_alert = (
                    self.storage.get_feishu_ops_alert_by_msg_id(parent_id)
                    or self.storage.get_feishu_ops_alert_by_msg_id(root_id)
                )

            # 2. 主动发「绑定」 / 「重置运营」 / 「清空暂存图」
            if text in ("绑定", "重新绑定", "bind"):
                self.bind_target(open_id, "open_id")
                self._send_card_sync(
                    receive_id=reply_target,
                    receive_id_type=reply_type,
                    kind="bind",
                    title="微信小店客服 · 绑定已确认",
                    body="当前账号已处于绑定状态。\n\n" + self._build_status_summary_md(),
                )
                return

            if text in ("重置运营", "新商品", "清空暂存图", "清空图片") and self._staff_reset_executor and self._main_loop:
                clear_imgs = True
                fut = asyncio.run_coroutine_threadsafe(
                    self._staff_reset_executor(open_id, clear_imgs),
                    self._main_loop,
                )
                try:
                    info = fut.result(timeout=10)
                    self._send_text_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        text=f"已重置运营上下文（epoch={info.get('epoch')}），清空暂存图 {info.get('cleared_images', 0)} 张。",
                    )
                except Exception as exc:
                    self._send_text_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        text=f"重置运营会话失败：{exc}",
                    )
                return

            # 2.5 手动上下文压缩指令：「压缩」 / 「压缩上下文」 / 「/compact」
            if text.lower() in ("压缩", "压缩上下文", "/compact", "compact") and self._staff_compact_executor and self._main_loop:
                asyncio.run_coroutine_threadsafe(
                    self._run_staff_compact_async(
                        open_id=open_id,
                        reply_target=reply_target,
                        reply_type=reply_type,
                    ),
                    self._main_loop,
                )
                return

            # 2.6 LLM-First 统一模式：
            # 当启用 Boss LLM Agent 时，除「引用买家卡片直接打字」保持 0 延迟原样直发外，
            # 其余所有自然语言消息（审批/代聊/查状态/预约/知识库/商品/订单/BI/记忆）全部直入 LLM 大脑！
            if self._staff_ops_executor and self._main_loop and text:
                if quoted_buyer_id:
                    ai_prefix = re.match(r"^(?:@ai|帮我|查一下|分析|润色|看看|诊断|总结|恢复ai|开启ai)", text, flags=re.IGNORECASE)
                    if not ai_prefix:
                        self._execute_wechat_reply(
                            buyer_id=quoted_buyer_id,
                            text=text,
                            reply_target=reply_target,
                            reply_type=reply_type,
                        )
                        return
                    buyer_sess = self.storage.get_session(quoted_buyer_id) or {}
                    b_label = buyer_sess.get("remark") or mask_feishu_id(quoted_buyer_id)
                    quoted_ops_alert = {
                        "title": f"引用微信买家会话：{b_label} (buyer_id={quoted_buyer_id})",
                        "body": f"状态：{buyer_sess.get('state')}｜原因：{buyer_sess.get('handoff_reason') or '无'}",
                    }
                asyncio.run_coroutine_threadsafe(
                    self._run_staff_ops_async(
                        open_id=open_id,
                        text=text,
                        reply_target=reply_target,
                        reply_type=reply_type,
                        quoted_ops_alert=quoted_ops_alert,
                    ),
                    self._main_loop,
                )
                return

            # 3. 远程审批指令：同意 #1 / 拒绝 #1 原因 / 转人工 #1
            m_cmd = re.match(r"^(同意|通过|批准|拒绝|驳回|转人工)\s*#?(\d+)\s*(.*)$", text)
            if m_cmd and self._approval_executor and self._main_loop:
                verb, aid_str, note = m_cmd.group(1), m_cmd.group(2), m_cmd.group(3).strip()
                aid = int(aid_str)
                decision = (
                    "APPROVE"
                    if verb in ("同意", "通过", "批准")
                    else ("REJECT" if verb in ("拒绝", "驳回") else "ESCALATE")
                )
                fut = asyncio.run_coroutine_threadsafe(
                    self._approval_executor(aid, decision, note or f"飞书远程{verb}"),
                    self._main_loop,
                )
                try:
                    updated = fut.result(timeout=15)
                    self._send_card_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        kind="bind",
                        title=f"微信小店客服 · 审批单 #{aid} 已处理",
                        body=f"执行结果：**{updated.get('status', decision)}**\n备注：{updated.get('decision_note', note or '无')}",
                    )
                except Exception as exc:
                    self._send_card_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        kind="handoff",
                        title=f"微信小店客服 · 审批单 #{aid} 处理失败",
                        body=f"原因：{exc}",
                    )
                return

            # 4. 恢复 AI 托管指令（支持引用卡片发「恢复AI」，或发「恢复AI 客户名」）
            m_resume = re.match(r"^(?:恢复ai|开启ai|结束接管|交还ai)(?:\s+(.+))?$", text, flags=re.IGNORECASE)
            if m_resume and self._state_executor and self._main_loop:
                arg = (m_resume.group(1) or "").strip()
                target_buyer = quoted_buyer_id
                if not target_buyer and arg:
                    matched = self.storage.find_buyer_by_query(arg)
                    target_buyer = str(matched["buyer_id"]) if matched else ""
                if not target_buyer:
                    handoffs = self._active_handoff_sessions()
                    if len(handoffs) >= 2:
                        self._send_card_sync(
                            receive_id=reply_target,
                            receive_id_type=reply_type,
                            kind="handoff",
                            title="微信小店客服 · 请指定要恢复 AI 的客户",
                            body=self._format_ambiguous_handoff_body(
                                handoffs,
                                "请长按引用对应买家卡片发 `恢复AI`，或发 `恢复AI 客户备注`。",
                            ),
                        )
                        return
                    target_buyer = self._resolve_active_handoff_buyer()
                if not target_buyer:
                    self._send_card_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        kind="info",
                        title="微信小店客服 · 未找到可恢复会话",
                        body="当前没有处于人工接管中的会话；可发 `状态` 查看列表。",
                    )
                    return
                fut = asyncio.run_coroutine_threadsafe(
                    self._state_executor(target_buyer, STATE_AI_ACTIVE, "飞书远程恢复AI", notify_buyer=True),
                    self._main_loop,
                )
                try:
                    fut.result(timeout=15)
                    if self.storage.get_setting("feishu_active_buyer_id") == target_buyer:
                        self.storage.set_setting("feishu_active_buyer_id", "")
                    self._send_card_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        kind="bind",
                        title="微信小店客服 · 已恢复 AI 托管",
                        body=f"已将 **{self._buyer_display_name(target_buyer)}** 切回 AI 自动托管，并已通知买家。",
                    )
                except Exception as exc:
                    self._send_card_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        kind="handoff",
                        title="微信小店客服 · 恢复 AI 失败",
                        body=f"原因：{exc}",
                    )
                return

            # 5. 手动接管指令：接管 <客户备注或ID>
            m_take = re.match(r"^(?:接管|人工接管)\s+(.+)$", text)
            if m_take and self._state_executor and self._main_loop:
                matched = self.storage.find_buyer_by_query(m_take.group(1).strip())
                if not matched:
                    self._send_card_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        kind="info",
                        title="微信小店客服 · 未找到客户",
                        body=f"未匹配到客户「{m_take.group(1).strip()}」，请检查备注名或发 `状态` 查看。",
                    )
                    return
                bid = str(matched["buyer_id"])
                fut = asyncio.run_coroutine_threadsafe(
                    self._state_executor(bid, STATE_HUMAN_HANDOFF, "飞书远程人工接管", notify_buyer=False),
                    self._main_loop,
                )
                try:
                    fut.result(timeout=15)
                except Exception as exc:
                    self._send_card_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        kind="handoff",
                        title="微信小店客服 · 接管失败",
                        body=f"原因：{exc}",
                    )
                    return
                self.storage.set_setting("feishu_active_buyer_id", bid)
                self._send_card_sync(
                    receive_id=reply_target,
                    receive_id_type=reply_type,
                    kind="bind",
                    title=f"已接管 · {self._buyer_display_name(bid)}",
                    body="AI 已暂停。直接引用本卡片打字或发 `回复 内容` 即可发给该微信买家。",
                    link_buyer_id=bid,
                )
                return

            # 6. 引用/回复某个买家卡片 -> 无需任何前缀，直接发送给对应微信买家（防串人！）
            if quoted_buyer_id and text:
                self._execute_wechat_reply(
                    buyer_id=quoted_buyer_id,
                    text=text,
                    reply_target=reply_target,
                    reply_type=reply_type,
                )
                return

            # 7. 显式回复指令：`回复 内容` / `回复 客户名 内容` / `r 内容`
            m_reply = re.match(r"^(?:回复|r|发给)\s+(.+)$", text, flags=re.IGNORECASE | re.DOTALL)
            if m_reply:
                rest = m_reply.group(1).strip()
                target_buyer = ""
                reply_body = rest
                # 优先检查首词是否为指定客户备注/ID（如 `回复 管理员 好的马上安排`）
                parts = rest.split(None, 1)
                if len(parts) == 2:
                    cand = self.storage.find_buyer_by_query(parts[0])
                    if cand:
                        target_buyer = str(cand["buyer_id"])
                        reply_body = parts[1].strip()
                if not target_buyer:
                    handoffs = self._active_handoff_sessions()
                    if len(handoffs) >= 2:
                        self._send_card_sync(
                            receive_id=reply_target,
                            receive_id_type=reply_type,
                            kind="handoff",
                            title="微信小店客服 · 多客户接管中（防串人拦截）",
                            body=self._format_ambiguous_handoff_body(
                                handoffs,
                                "请长按引用对应客户的卡片直接打字，或发 `回复 客户备注 内容`。",
                            ),
                        )
                        return
                    target_buyer = self._resolve_active_handoff_buyer()
                if not target_buyer:
                    self._send_card_sync(
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                        kind="info",
                        title="微信小店客服 · 请指定回复对象",
                        body="当前没有活跃的人工接管会话。请使用 `回复 客户备注 内容`（如 `回复 管理员 好的`）或引用买家卡片回复。",
                    )
                    return
                if not reply_body:
                    return
                self._execute_wechat_reply(
                    buyer_id=target_buyer,
                    text=reply_body,
                    reply_target=reply_target,
                    reply_type=reply_type,
                )
                return

            # 8. 其余自然语言消息：非阻塞派发给管理员专属「商品运营 AI 助手」（支持引用预警卡片、4 秒进度提示、180s 超时）
            if text and self._staff_ops_executor and self._main_loop:
                asyncio.run_coroutine_threadsafe(
                    self._run_staff_ops_async(
                        open_id=open_id,
                        text=text,
                        reply_target=reply_target,
                        reply_type=reply_type,
                        quoted_ops_alert=quoted_ops_alert,
                    ),
                    self._main_loop,
                )
                return

            # 9. 未启用运营助手时的默认安全兜底：返回实时待办
            self._send_card_sync(
                receive_id=reply_target,
                receive_id_type=reply_type,
                kind="info",
                title="微信小店客服 · 当前实时待办",
                body=self._build_status_summary_md(),
            )
        except Exception as exc:
            logger.warning("Feishu incoming message error: %s", exc)

    async def _run_staff_compact_async(
        self,
        *,
        open_id: str,
        reply_target: str,
        reply_type: str,
    ) -> None:
        if not self._staff_compact_executor:
            return
        try:
            res = await asyncio.wait_for(self._staff_compact_executor(open_id), timeout=90.0)
            if not res.get("compacted"):
                msg = (
                    f"{res.get('message') or '当前无需压缩。'}\n"
                    f"当前消息：{res.get('messages_count', 0)} 条 · 估算占用 {res.get('usage_pct', 0)}%"
                )
            else:
                msg = (
                    f"已完成上下文压缩：\n"
                    f"• 压缩消息：{res.get('older_count', 0)} 条（保留最近 {res.get('kept_count', 0)} 条）\n"
                    f"• 占用变化：{res.get('before_pct', 0)}% → {res.get('after_pct', 0)}%（{res.get('before_tokens', 0)} → {res.get('after_tokens', 0)} tok）\n"
                    f"• 新沉淀长期记忆：{res.get('distilled_count', 0)} 条"
                )
            await self.send_formatted_reply(msg, receive_id=reply_target, receive_id_type=reply_type)
        except Exception as exc:
            await self.send_formatted_reply(
                f"上下文压缩失败：{exc}",
                receive_id=reply_target,
                receive_id_type=reply_type,
            )

    async def _run_staff_image_triage_async(
        self,
        *,
        open_id: str,
        img_bytes: bytes,
        filename: str,
        reply_target: str,
        reply_type: str,
    ) -> None:
        if not self._staff_image_triage_executor:
            return
        try:
            res = await asyncio.wait_for(
                self._staff_image_triage_executor(img_bytes, filename, open_id),
                timeout=120.0,
            )
            if res.get("mode") == "staged_product_photo":
                if res.get("ok"):
                    cnt = int(res.get("staged_count", 1))
                    ready_tip = (
                        "主图数量已达标（≥3 张），直接告诉我商品信息（名称/售价/库存）即可上架。"
                        if cnt >= 3
                        else f"还差 {3 - cnt} 张主图，继续发送商品图即可。"
                    )
                    await self.send_formatted_reply(
                        f"已识别为商品主图并上传微信图床（当前 {cnt}/3+ 张，尺寸 {res.get('width')}x{res.get('height')}）。\n{ready_tip}",
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                    )
                else:
                    await self.send_formatted_reply(
                        f"商品主图上传失败：{res.get('errmsg') or '未知错误'}",
                        receive_id=reply_target,
                        receive_id_type=reply_type,
                    )
            else:
                reply_md = str(res.get("reply") or "已完成截图分析。")
                await self.send_formatted_reply(reply_md, receive_id=reply_target, receive_id_type=reply_type)
        except Exception as exc:
            await self.send_formatted_reply(
                f"图片处理失败：{exc}",
                receive_id=reply_target,
                receive_id_type=reply_type,
            )

    async def _run_staff_ops_async(
        self,
        *,
        open_id: str,
        text: str,
        reply_target: str,
        reply_type: str,
        quoted_ops_alert: dict[str, Any] | None = None,
    ) -> None:
        """在主事件循环中异步执行全能 AI 店长指令，4 秒轻量提示，自适应富文本/原生表格渲染。"""
        if not self._staff_ops_executor:
            return

        async def _progress_hint() -> None:
            try:
                await asyncio.sleep(4.0)
                await self.send_formatted_reply(
                    "⏳ 正在处理中，请稍候…",
                    receive_id=reply_target,
                    receive_id_type=reply_type,
                )
            except asyncio.CancelledError:
                return
            except Exception:
                return

        hint_task = asyncio.create_task(_progress_hint())
        try:
            accepts_three = False
            try:
                sig = inspect.signature(self._staff_ops_executor)
                params = list(sig.parameters.values())
                accepts_three = len(params) >= 3 or any(
                    p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
                )
            except Exception:
                accepts_three = False

            if accepts_three:
                coro = self._staff_ops_executor(open_id, text, quoted_ops_alert)
            else:
                effective_txt = text
                if quoted_ops_alert:
                    q_title = str(quoted_ops_alert.get("title") or "").strip()
                    q_body = str(quoted_ops_alert.get("body") or "").strip()[:700]
                    effective_txt = (
                        f"【管理员引用的飞书预警卡片】\n标题：{q_title}\n内容：{q_body}\n\n"
                        f"【管理员指令】{text}"
                    )
                coro = self._staff_ops_executor(open_id, effective_txt)

            ops_res = await asyncio.wait_for(coro, timeout=180.0)
            hint_task.cancel()
            reply_md = str((ops_res or {}).get("reply") or "已处理完成。")
            if (ops_res or {}).get("auto_compacted"):
                reply_md += "\n\n（已自动压缩早期上下文并沉淀长期记忆）"
            await self.send_formatted_reply(
                reply_md,
                receive_id=reply_target,
                receive_id_type=reply_type,
            )
        except Exception as exc:
            hint_task.cancel()
            err_msg = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            if isinstance(exc, asyncio.TimeoutError):
                err_msg = "操作执行超过 180 秒超时（微信接口响应较慢），建议拆分为单条指令重试。"
            await self.send_formatted_reply(
                f"处理指令时出现异常：{err_msg}",
                receive_id=reply_target,
                receive_id_type=reply_type,
            )

    def _run_ws_forever(self) -> None:
        backoff_seq = (2.0, 5.0, 15.0, 30.0)
        attempt = 0
        while not self._stop_event.is_set():
            thread_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(thread_loop)
            started_at = time.time()
            try:
                import lark_oapi as lark
                from lark_oapi.ws import client as ws_mod

                # 为飞书长连接线程绑定独立事件循环，避免与 Uvicorn 主循环冲突
                ws_mod.loop = thread_loop
                builder = (
                    lark.EventDispatcherHandler.builder("", "")
                    .register_p2_im_message_receive_v1(self._handle_incoming_message)
                )
                # 静默忽略已读回执事件，消除无害的 processor not found 日志噪音
                if hasattr(builder, "register_p2_im_message_message_read_v1"):
                    builder = builder.register_p2_im_message_message_read_v1(lambda _d: None)
                event_handler = builder.build()
                ws_client = lark.ws.Client(
                    self.app_id,
                    self.app_secret,
                    event_handler=event_handler,
                    log_level=lark.LogLevel.WARNING,
                )
                self._ws_connected = True
                self._ws_error = ""
                ws_client.start()
                if not self._stop_event.is_set():
                    self._ws_connected = False
                    self._ws_error = "ws_client exited unexpectedly, reconnecting"
            except Exception as exc:
                self._ws_connected = False
                self._ws_error = str(exc)[:180]
                logger.warning("Feishu WS disconnected: %s", exc)
            finally:
                try:
                    thread_loop.close()
                except Exception:
                    pass

            if self._stop_event.is_set():
                break
            # 若本次稳定运行超过 60 秒后才断线，重置退避步长
            if time.time() - started_at > 60.0:
                attempt = 0
            delay = backoff_seq[min(attempt, len(backoff_seq) - 1)]
            attempt += 1
            self._ws_reconnects += 1
            try:
                self.storage.add_event(
                    "feishu_ws_reconnecting",
                    "feishu_bot",
                    {"attempt": self._ws_reconnects, "delay_s": delay, "error": self._ws_error},
                )
            except Exception:
                pass
            self._stop_event.wait(delay)

    async def startup(self) -> None:
        if not self.enabled:
            return
        self._stop_event.clear()
        self._main_loop = asyncio.get_running_loop()
        await self.refresh_bot_info()
        if self._ws_thread is None or not self._ws_thread.is_alive():
            self._ws_thread = threading.Thread(
                target=self._run_ws_forever,
                name="feishu-ws-listener",
                daemon=True,
            )
            self._ws_thread.start()

    async def shutdown(self) -> None:
        self._stop_event.set()
        self._ws_connected = False
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
