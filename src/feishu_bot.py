from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections import deque
from typing import Any, Callable

import httpx

from src.storage import STATE_HUMAN_HANDOFF, STATE_WAITING_APPROVAL, Storage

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
    ) -> None:
        self.app_id = app_id.strip()
        self.app_secret = app_secret.strip()
        self.storage = storage
        self.default_receive_id = default_receive_id.strip()
        self._approval_executor = approval_executor

        self._token: str = ""
        self._token_expire_at: float = 0.0
        self._token_lock = threading.Lock()
        self._bot_name: str = ""
        self._ws_connected: bool = False
        self._ws_error: str = ""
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
        emoji = "💰" if kind == "approval" else ("🙋" if kind == "handoff" else ("✅" if kind == "bind" else "🔔"))
        template = (
            "red"
            if kind == "approval"
            else ("orange" if kind == "handoff" else ("green" if kind == "bind" else "blue"))
        )
        lines = [body]
        if extra.get("amount"):
            lines.append(f"**涉及金额**：¥{float(extra['amount']):.2f}")
        if extra.get("approval_id"):
            aid = extra["approval_id"]
            lines.append(f"**审批工单**：`#{aid}`")
            lines.append("---")
            lines.append(f"💡 可直接回复：`同意 #{aid}` ｜ `拒绝 #{aid} 原因` ｜ `转人工 #{aid}`")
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
                return True, 200, ""
            return False, resp.status_code, f"code={data.get('code')} {data.get('msg') or resp.text[:160]}"
        except Exception as exc:
            return False, 0, str(exc)[:180]

    def _send_card_sync(
        self,
        *,
        receive_id: str,
        receive_id_type: str,
        kind: str,
        title: str,
        body: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        try:
            tok = self._get_token_sync()
            card = self.build_card_content(kind=kind, title=title, body=body, extra=extra)
            with httpx.Client(timeout=8.0) as client:
                client.post(
                    f"{self.BASE_URL}/im/v1/messages",
                    params={"receive_id_type": receive_id_type},
                    headers={"Authorization": f"Bearer {tok}"},
                    json={
                        "receive_id": receive_id,
                        "msg_type": "interactive",
                        "content": json.dumps(card, ensure_ascii=False),
                    },
                )
        except Exception as exc:
            logger.warning("Feishu sync reply failed: %s", exc)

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
        if pending:
            lines.append("\n**待审批明细：**")
            for a in pending[:5]:
                amt = float((a.get("payload") or {}).get("amount", 0) or 0)
                lines.append(f"• `#{a['id']}` ¥{amt:.2f} — {a.get('summary', '')[:60]}")
            lines.append("\n回复 `同意 #单号`、`拒绝 #单号 原因` 或 `转人工 #单号` 即可处理。")
        if drafts:
            lines.append("\n**待确认预约草稿：**")
            for b in drafts[:3]:
                lines.append(
                    f"• `预约#{b['id']}` {b.get('service_type')} {b.get('district')} {b.get('house_type')} {b.get('house_area')} {b.get('preferred_time')}"
                )
        return "\n".join(lines)

    def _handle_incoming_message(self, data: Any) -> None:
        """处理飞书长连接收到的单聊/群聊消息：自动绑定 open_id + 支持远程查询状态与审批"""
        try:
            event = getattr(data, "event", None)
            if not event:
                return
            msg = getattr(event, "message", None)
            sender = getattr(event, "sender", None)
            sender_id = getattr(sender, "sender_id", None) if sender else None
            open_id = str(getattr(sender_id, "open_id", "") or "").strip()
            msg_id = str(getattr(msg, "message_id", "") or "").strip()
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
                        "后续有**大额退款待审批**或**买家要求转人工**时，将第一时间私聊推送卡片到您的手机。\n\n"
                        "您随时可以发以下指令：\n"
                        "• `状态` — 查看当前待审批、待人工与预约草稿\n"
                        "• `同意 #1` / `拒绝 #1 原因` / `转人工 #1` — 直接在飞书完成审批"
                    ),
                )
                return

            # 安全隔离：已绑定后，仅允许绑定本人操作远程审批与状态查询
            if bound_id.startswith("ou_") and open_id != bound_id:
                self._send_card_sync(
                    receive_id=reply_target,
                    receive_id_type=reply_type,
                    kind="info",
                    title="微信小店客服 · 访问受限",
                    body="当前机器人已绑定指定管理员账号，您暂无操作权限。",
                )
                return

            # 2. 主动发「绑定」：确认当前绑定并回传当前待办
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

            # 4. 默认回复实时待办状态与快捷指令提示
            self._send_card_sync(
                receive_id=reply_target,
                receive_id_type=reply_type,
                kind="info",
                title="微信小店客服 · 当前实时待办",
                body=self._build_status_summary_md(),
            )
        except Exception as exc:
            logger.warning("Feishu incoming message error: %s", exc)

    def _run_ws_forever(self) -> None:
        thread_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(thread_loop)
        try:
            import lark_oapi as lark
            from lark_oapi.ws import client as ws_mod

            # 为飞书长连接线程绑定独立事件循环，避免与 Uvicorn 主循环冲突
            ws_mod.loop = thread_loop
            event_handler = (
                lark.EventDispatcherHandler.builder("", "")
                .register_p2_im_message_receive_v1(self._handle_incoming_message)
                .build()
            )
            ws_client = lark.ws.Client(
                self.app_id,
                self.app_secret,
                event_handler=event_handler,
                log_level=lark.LogLevel.WARNING,
            )
            self._ws_connected = True
            self._ws_error = ""
            ws_client.start()
        except Exception as exc:
            self._ws_connected = False
            self._ws_error = str(exc)[:180]
            logger.warning("Feishu WS thread stopped: %s", exc)
        finally:
            try:
                thread_loop.close()
            except Exception:
                pass

    async def startup(self) -> None:
        if not self.enabled:
            return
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
        self._ws_connected = False
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
