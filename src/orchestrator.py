import asyncio
import time
from typing import Any

from src.agent import EcomAgent
from src.channels.base import ChannelAdapter
from src.storage import (
    STATE_AI_ACTIVE,
    STATE_HUMAN_HANDOFF,
    STATE_WAITING_APPROVAL,
    Storage,
)


class SessionOrchestrator:
    """
    核心会话编排层：
    1. MsgId 去重（防微信 5 秒超时重试导致重复回复）
    2. 消息防抖聚合（合并买家 2 秒内连发的碎消息成一轮推理）
    3. 会话状态机（AI_ACTIVE / WAITING_APPROVAL / HUMAN_HANDOFF）
    4. 人工接管回复与高危工单审批闭环
    """

    DEDUP_TTL_SECONDS = 300.0
    RESUME_AI_PATTERNS = (
        "开启ai",
        "打开ai",
        "恢复ai",
        "返回ai",
        "切回ai",
        "找ai",
        "唤醒ai",
        "智能客服",
        "退出人工",
        "结束人工",
    )

    def _cancel_pending_debounce(self, buyer_id: str) -> None:
        self._pending_texts.pop(buyer_id, None)
        old_task = self._debounce_tasks.pop(buyer_id, None)
        if old_task and not old_task.done():
            old_task.cancel()

    @classmethod
    def _is_resume_ai_command(cls, text: str) -> bool:
        compact = "".join(text.lower().split())
        if not compact or len(compact) > 20:
            return False
        return any(p in compact for p in cls.RESUME_AI_PATTERNS)

    def __init__(
        self,
        storage: Storage,
        adapter: ChannelAdapter,
        agent: EcomAgent,
        debounce_seconds: float = 2.0,
    ) -> None:
        self.storage = storage
        self.adapter = adapter
        self.agent = agent
        self.debounce_seconds = debounce_seconds

        self._seen_msg_ids: dict[str, float] = {}
        self._pending_texts: dict[str, list[str]] = {}
        self._debounce_tasks: dict[str, asyncio.Task[None]] = {}
        self._buyer_locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, buyer_id: str) -> asyncio.Lock:
        if buyer_id not in self._buyer_locks:
            self._buyer_locks[buyer_id] = asyncio.Lock()
        return self._buyer_locks[buyer_id]

    def is_duplicate_msg(self, msg_id: str) -> bool:
        if not msg_id:
            return False
        now = time.time()
        # 清理过期记录
        expired = [k for k, ts in self._seen_msg_ids.items() if now - ts > self.DEDUP_TTL_SECONDS]
        for k in expired:
            del self._seen_msg_ids[k]

        if msg_id in self._seen_msg_ids:
            return True
        self._seen_msg_ids[msg_id] = now
        return False

    async def handle_incoming_buyer_message(
        self,
        buyer_id: str,
        text: str,
        channel: str = "web_sim",
        msg_id: str = "",
        bypass_debounce: bool = False,
    ) -> dict[str, Any]:
        """接收入站买家消息：先落盘，再根据当前会话状态决定直达人工还是进防抖队列"""
        if self.is_duplicate_msg(msg_id):
            self.storage.add_event("dedup_dropped", buyer_id, {"msg_id": msg_id})
            return {"status": "duplicate_ignored", "msg_id": msg_id}

        session = self.storage.ensure_session(buyer_id, channel=channel)
        self.storage.add_message(
            buyer_id=buyer_id,
            role="buyer",
            content=text,
            msg_id=msg_id,
            channel=channel,
        )

        # 若当前已转人工：先检查买家是否主动发送了“开启AI/智能客服”切回指令；否则 AI 严格闭嘴并提醒人工
        if session["state"] == STATE_HUMAN_HANDOFF:
            if self._is_resume_ai_command(text):
                self.storage.set_session_state(buyer_id, STATE_AI_ACTIVE, "")
                self.storage.clear_unread(buyer_id)
                self.storage.add_event("ai_resumed_by_buyer", buyer_id, {"channel": channel, "text": text})
                welcome_back = "已为您重新开启智能客服小助手，请问有什么可以帮您？如需再次转人工，随时回复「转人工」即可。"
                await self._deliver_reply(buyer_id, "ai", welcome_back, channel=channel, model="state_machine")
                return {"status": "ai_resumed_by_buyer", "state": STATE_AI_ACTIVE}

            self.storage.bump_unread(buyer_id, 1)
            self.storage.add_event(
                "handoff_message_routed",
                buyer_id,
                {"channel": channel, "text": text, "state": STATE_HUMAN_HANDOFF},
            )
            return {"status": "routed_to_human", "state": STATE_HUMAN_HANDOFF}

        # 若有挂起中的人工审批：若买家触发投诉/转人工红线则立刻升级转人工，否则告知仍在审核并同步人工未读
        if session["state"] == STATE_WAITING_APPROVAL:
            self.storage.bump_unread(buyer_id, 1)
            hit_kw = next((kw for kw in self.agent.REDLINE_KEYWORDS if kw in text), "")
            if hit_kw:
                reason = f"审批等待期间命中红线/转人工：{hit_kw}"
                self.storage.set_session_state(buyer_id, STATE_HUMAN_HANDOFF, reason)
                self.storage.add_event("handoff_triggered", buyer_id, {"reason": reason, "text": text})
                notice = "非常理解您的心情，已优先为您转接人工客服介入处理，人工客服正在查看您的审批单和聊天记录，请稍候。"
                await self._deliver_reply(buyer_id, "ai", notice, channel=channel, model="guardrail")
                return {"status": "escalated_from_approval", "state": STATE_HUMAN_HANDOFF}

            notice = "您的退款审批申请正在由值班客服审核中，请稍候；如有补充说明人工客服也能直接看到哦。"
            await self._deliver_reply(buyer_id, "ai", notice, channel=channel, model="state_machine")
            return {"status": "waiting_approval", "state": STATE_WAITING_APPROVAL}

        # 正常 AI 托管状态：进入防抖聚合窗口（合并连续碎消息）
        if bypass_debounce or self.debounce_seconds <= 0:
            await self._process_merged_turn(buyer_id, [text], channel=channel)
            return {"status": "processed_immediately", "state": self.storage.get_session(buyer_id)["state"]}

        self._pending_texts.setdefault(buyer_id, []).append(text)
        old_task = self._debounce_tasks.get(buyer_id)
        if old_task and not old_task.done():
            old_task.cancel()

        self._debounce_tasks[buyer_id] = asyncio.create_task(
            self._debounced_flush(buyer_id, channel)
        )
        return {
            "status": "buffered_for_debounce",
            "debounce_seconds": self.debounce_seconds,
            "buffered_count": len(self._pending_texts[buyer_id]),
        }

    async def _debounced_flush(self, buyer_id: str, channel: str) -> None:
        try:
            await asyncio.sleep(self.debounce_seconds)
            texts = self._pending_texts.pop(buyer_id, [])
            if texts:
                if len(texts) > 1:
                    self.storage.add_event(
                        "debounce_merged",
                        buyer_id,
                        {"merged_count": len(texts), "parts": texts},
                    )
                await self._process_merged_turn(buyer_id, texts, channel=channel)
        except asyncio.CancelledError:
            # 买家在窗口内发来了下一条消息，重新计时
            return

    async def _process_merged_turn(self, buyer_id: str, texts: list[str], channel: str) -> None:
        merged_text = "\n".join(texts)
        async with self._get_lock(buyer_id):
            session = self.storage.ensure_session(buyer_id, channel=channel)
            if session["state"] != STATE_AI_ACTIVE:
                return

            history = self.storage.list_messages(buyer_id, limit=20)
            t0 = time.perf_counter()
            result = await self.agent.respond(buyer_id, merged_text, history)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

            # 处理状态流转
            if result.handoff_reason:
                self.storage.set_session_state(buyer_id, STATE_HUMAN_HANDOFF, result.handoff_reason)
                self.storage.bump_unread(buyer_id, 1)
                self.storage.add_event(
                    "handoff_triggered",
                    buyer_id,
                    {"reason": result.handoff_reason, "merged_text": merged_text},
                )
            elif result.approval_request:
                req = result.approval_request
                approval = self.storage.create_approval(
                    buyer_id=buyer_id,
                    action_type=req["action_type"],
                    summary=req["summary"],
                    payload=req["payload"],
                )
                self.storage.set_session_state(
                    buyer_id,
                    STATE_WAITING_APPROVAL,
                    f"待审批工单 #{approval['id']}：{req['action_type']}",
                )
                self.storage.bump_unread(buyer_id, 1)
                self.storage.add_event("approval_created", buyer_id, {"approval_id": approval["id"], **req})

            await self._deliver_reply(
                buyer_id=buyer_id,
                role="ai",
                text=result.reply,
                channel=channel,
                tool_calls=result.tool_calls,
                latency_ms=latency_ms,
                model=result.model,
                usage=result.usage,
            )

    async def _deliver_reply(
        self,
        buyer_id: str,
        role: str,
        text: str,
        channel: str,
        tool_calls: list[dict[str, Any]] | None = None,
        latency_ms: float = 0.0,
        model: str = "",
        usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        msg = self.storage.add_message(
            buyer_id=buyer_id,
            role=role,
            content=text,
            tool_calls=tool_calls,
            latency_ms=latency_ms,
            channel=channel,
        )
        # 仅当入站渠道为真实微信小店时调 commkf/sendmsg 回发买家（web_sim 模拟买家只落盘给前端轮询）
        send_res: dict[str, Any] = {"skipped": True}
        if channel == "wechat":
            try:
                send_res = await self.adapter.send_text(buyer_id, text)
            except Exception as exc:
                send_res = {"error": str(exc)}
                self.storage.add_event("sendmsg_error", buyer_id, {"error": str(exc)})
        self.storage.add_event(
            "reply_sent",
            buyer_id,
            {
                "role": role,
                "channel": channel,
                "model": model,
                "latency_ms": latency_ms,
                "usage": usage or {},
                "tools": [t["tool"] for t in (tool_calls or [])],
                "send_res": send_res,
            },
        )
        return msg

    async def staff_reply(self, buyer_id: str, text: str, auto_pause_ai: bool = True) -> dict[str, Any]:
        """
        人工客服在自研工作台直接给买家发消息。
        默认开启 auto_pause_ai=True：一旦人工开口回复，自动暂停 AI 接管并取消挂起防抖，杜绝人机抢话。
        """
        session = self.storage.ensure_session(buyer_id)
        self._cancel_pending_debounce(buyer_id)
        if auto_pause_ai and session["state"] == STATE_AI_ACTIVE:
            self.storage.set_session_state(buyer_id, STATE_HUMAN_HANDOFF, "人工客服主动回复，已自动暂停 AI")
            self.storage.add_event(
                "state_changed",
                buyer_id,
                {"state": STATE_HUMAN_HANDOFF, "reason": "人工客服主动回复，已自动暂停 AI"},
            )
        self.storage.clear_unread(buyer_id)
        return await self._deliver_reply(
            buyer_id=buyer_id,
            role="human_staff",
            text=text,
            channel=session["channel"],
        )

    async def staff_set_state(
        self,
        buyer_id: str,
        state: str,
        reason: str = "",
        notify_buyer: bool = True,
    ) -> dict[str, Any]:
        """人工手动接管或一键恢复 AI 托管（恢复 AI 时默认通知买家）"""
        prev = self.storage.ensure_session(buyer_id)
        prev_state = prev["state"]
        if state == STATE_HUMAN_HANDOFF:
            self._cancel_pending_debounce(buyer_id)
        updated = self.storage.set_session_state(buyer_id, state, reason)
        if state == STATE_AI_ACTIVE:
            self.storage.clear_unread(buyer_id)
        self.storage.add_event("state_changed", buyer_id, {"state": state, "reason": reason, "prev_state": prev_state})

        if notify_buyer and prev_state != STATE_AI_ACTIVE and state == STATE_AI_ACTIVE:
            notice = "人工客服已结束本次接待，已为您重新切换回智能客服小助手，随时可以继续咨询哦。"
            await self._deliver_reply(
                buyer_id=buyer_id,
                role="ai",
                text=notice,
                channel=prev["channel"],
                model="state_machine",
            )
        return updated

    def reset_session(self, buyer_id: str) -> dict[str, Any]:
        """归档保存后清空指定买家对话上下文与待审批单，重置为全新客户状态"""
        self._cancel_pending_debounce(buyer_id)
        res = self.storage.reset_session(buyer_id)
        self.storage.add_event(
            "session_reset",
            buyer_id,
            {
                "deleted_messages": res["deleted_messages"],
                "deleted_approvals": res["deleted_approvals"],
                "archive_file": res.get("archive_file", ""),
            },
        )
        return res

    async def staff_decide_approval(self, approval_id: int, decision: str, note: str = "") -> dict[str, Any]:
        """人工审批高危操作（同意 -> 调用业务写 API -> 通知买家 -> 恢复 AI 托管）"""
        approval = self.storage.get_approval(approval_id)
        if not approval:
            raise ValueError(f"审批单 #{approval_id} 不存在")
        if approval["status"] != "PENDING":
            raise ValueError(f"审批单 #{approval_id} 已被处理（当前状态：{approval['status']}）")

        buyer_id = approval["buyer_id"]
        session = self.storage.ensure_session(buyer_id)
        payload = approval["payload"]
        as_id = payload.get("aftersale_order_id", "")

        if decision == "APPROVE":
            api_res = await self.adapter.accept_aftersale(as_id)
            updated = self.storage.decide_approval(approval_id, "APPROVED", note or "人工审核通过")
            reply_text = (
                f"好消息！您的售后退款申请（{as_id}，金额 ¥{payload.get('amount', 0):.2f}）已审核通过，"
                "款项将原路退回，请注意查收。"
            )
            tool_calls = [{"tool": "accept_aftersale", "args": {"aftersale_order_id": as_id}, "result": api_res}]
        else:
            reject_reason = note or "不符合当前退款条件，建议联系人工客服沟通"
            api_res = await self.adapter.reject_aftersale(as_id, reject_reason)
            updated = self.storage.decide_approval(approval_id, "REJECTED", reject_reason)
            reply_text = f"抱歉，您的售后申请（{as_id}）暂未通过审核，原因：{reject_reason}。如有疑问可随时回复我转人工沟通。"
            tool_calls = [
                {
                    "tool": "reject_aftersale",
                    "args": {"aftersale_order_id": as_id, "reason": reject_reason},
                    "result": api_res,
                }
            ]

        self.storage.set_session_state(buyer_id, STATE_AI_ACTIVE, "")
        self.storage.clear_unread(buyer_id)
        await self._deliver_reply(
            buyer_id=buyer_id,
            role="human_staff",
            text=reply_text,
            channel=session["channel"],
            tool_calls=tool_calls,
        )
        self.storage.add_event(
            "approval_decided",
            buyer_id,
            {"approval_id": approval_id, "decision": decision, "api_res": api_res},
        )
        return updated or {}
