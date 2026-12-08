import asyncio
import time
import uuid
from typing import Any

from src.agent import BuyerRuntimeContext, CardPayload, LangGraphEcomAgent
from src.channels.base import ChannelAdapter
from src.notifier import StaffNotifier
from src.storage import (
    STATE_AI_ACTIVE,
    STATE_HUMAN_HANDOFF,
    STATE_WAITING_APPROVAL,
    Storage,
)


class SessionOrchestrator:
    """
    核心会话编排层（对接 LangGraph v1.x 统一状态图）：
    1. MsgId 去重（防微信 5 秒超时重试导致重复回复）
    2. 消息防抖聚合（合并买家 2 秒内连发的碎消息成一轮推理，并透传结构化卡片载荷）
    3. 会话状态机（AI_ACTIVE / WAITING_APPROVAL / HUMAN_HANDOFF）
    4. 原生 LangGraph interrupt() / Command(resume=...) 审批闭环与三层立体通知
    5. 人工接管回复同步写入 LangGraph Checkpoint，确保恢复 AI 后记忆无缝衔接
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
        self._pending_cards.pop(buyer_id, None)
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
        agent: LangGraphEcomAgent,
        *,
        notifier: StaffNotifier | None = None,
        debounce_seconds: float = 2.0,
    ) -> None:
        self.storage = storage
        self.adapter = adapter
        self.agent = agent
        self.notifier = notifier or StaffNotifier(enable_local_os_notify=False)
        self.debounce_seconds = debounce_seconds

        self._seen_msg_ids: dict[str, float] = {}
        self._pending_texts: dict[str, list[str]] = {}
        self._pending_cards: dict[str, CardPayload] = {}
        self._debounce_tasks: dict[str, asyncio.Task[None]] = {}
        self._buyer_locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, buyer_id: str) -> asyncio.Lock:
        if buyer_id not in self._buyer_locks:
            self._buyer_locks[buyer_id] = asyncio.Lock()
        return self._buyer_locks[buyer_id]

    def _buyer_label(self, session: dict[str, Any]) -> str:
        remark = str(session.get("remark") or "").strip()
        bid = str(session.get("buyer_id") or "")
        return f"{remark} ({bid[:10]})" if remark else bid

    def _build_ctx(
        self,
        session: dict[str, Any],
        *,
        channel: str | None = None,
        card: CardPayload | None = None,
    ) -> BuyerRuntimeContext:
        return BuyerRuntimeContext(
            buyer_id=str(session["buyer_id"]),
            channel=channel or str(session.get("channel") or "web_sim"),
            actor_role="buyer",
            session_remark=str(session.get("remark") or ""),
            session_note=str(session.get("note") or ""),
            trace_id=uuid.uuid4().hex[:12],
            incoming_card=card,
        )

    def is_duplicate_msg(self, msg_id: str) -> bool:
        if not msg_id:
            return False
        now = time.time()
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
        card: CardPayload | None = None,
    ) -> dict[str, Any]:
        """接收入站买家消息/卡片：先落盘，再按当前会话状态路由至人工、审批兜底或防抖队列"""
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

        # 1. HUMAN_HANDOFF：支持买家自助回复「开启AI」切回；否则 AI 严格静音并提醒人工
        if session["state"] == STATE_HUMAN_HANDOFF:
            if self._is_resume_ai_command(text):
                self.storage.set_session_state(buyer_id, STATE_AI_ACTIVE, "")
                self.storage.clear_unread(buyer_id)
                self.storage.add_event("ai_resumed_by_buyer", buyer_id, {"channel": channel, "text": text})
                try:
                    await self.agent.inject_ai_resumed_marker(
                        thread_id=self.storage.get_thread_id(buyer_id), source="buyer"
                    )
                except Exception:
                    pass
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

        # 2. WAITING_APPROVAL（LangGraph interrupt 挂起态）：
        #    若买家触发投诉/红线，则通过 Command(resume=ESCALATE) 优雅解除挂起并立即转人工
        if session["state"] == STATE_WAITING_APPROVAL:
            self.storage.bump_unread(buyer_id, 1)
            hit_kw = self.agent.policy.check_ingress_redline(text)
            if hit_kw:
                reason = f"审批等待期间命中红线/转人工：{hit_kw}"
                pending_apps = self.storage.list_approvals(status="PENDING", buyer_id=buyer_id)
                for pa in pending_apps:
                    t_id = pa.get("thread_id") or self.storage.get_thread_id(buyer_id)
                    try:
                        if await self.agent.has_pending_interrupt(thread_id=t_id):
                            await self.agent.resume_interrupt(
                                ctx=self._build_ctx(session, channel=channel),
                                thread_id=t_id,
                                decision="ESCALATE",
                                note=reason,
                            )
                    except Exception:
                        pass
                    self.storage.decide_approval(pa["id"], "ESCALATED", reason)

                self.storage.set_session_state(buyer_id, STATE_HUMAN_HANDOFF, reason)
                self.storage.add_event("handoff_triggered", buyer_id, {"reason": reason, "text": text})
                await self.notifier.notify_handoff_required(
                    buyer_label=self._buyer_label(session),
                    reason=reason,
                )
                notice = "非常理解您的心情，已优先为您转接人工客服介入处理，人工客服正在查看您的审批单和聊天记录，请稍候。"
                await self._deliver_reply(buyer_id, "ai", notice, channel=channel, model="guardrail")
                return {"status": "escalated_from_approval", "state": STATE_HUMAN_HANDOFF}

            notice = "您的退款审批申请正在由值班客服审核中，请稍候；如有补充说明人工客服也能直接看到哦。"
            await self._deliver_reply(buyer_id, "ai", notice, channel=channel, model="state_machine")
            return {"status": "waiting_approval", "state": STATE_WAITING_APPROVAL}

        # 3. AI_ACTIVE：进入防抖聚合窗口（卡片消息也支持与紧随其后的文字合并成一轮！）
        if bypass_debounce or self.debounce_seconds <= 0:
            await self._process_merged_turn(buyer_id, [text], channel=channel, card=card)
            return {"status": "processed_immediately", "state": self.storage.get_session(buyer_id)["state"]}

        self._pending_texts.setdefault(buyer_id, []).append(text)
        if card is not None:
            self._pending_cards[buyer_id] = card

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
            card = self._pending_cards.pop(buyer_id, None)
            if texts:
                if len(texts) > 1:
                    self.storage.add_event(
                        "debounce_merged",
                        buyer_id,
                        {"merged_count": len(texts), "parts": texts, "has_card": bool(card)},
                    )
                await self._process_merged_turn(buyer_id, texts, channel=channel, card=card)
        except asyncio.CancelledError:
            return

    async def _process_merged_turn(
        self,
        buyer_id: str,
        texts: list[str],
        channel: str,
        card: CardPayload | None = None,
    ) -> None:
        merged_text = "\n".join(texts)
        async with self._get_lock(buyer_id):
            session = self.storage.ensure_session(buyer_id, channel=channel)
            if session["state"] != STATE_AI_ACTIVE:
                return

            thread_id = self.storage.get_thread_id(buyer_id)
            ctx = self._build_ctx(session, channel=channel, card=card)
            t0 = time.perf_counter()
            result = await self.agent.invoke_turn(ctx=ctx, user_text=merged_text, thread_id=thread_id)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

            # 记录日级 Token 消耗（支撑预算熔断与工作台统计）
            if result.usage and result.usage.get("total_tokens", 0) > 0:
                self.storage.record_daily_usage(
                    prompt_tokens=result.usage.get("prompt_tokens", 0),
                    completion_tokens=result.usage.get("completion_tokens", 0),
                    total_tokens=result.usage.get("total_tokens", 0),
                    requests=1,
                )

            # 状态流转 + 三层通知触发
            if result.handoff_reason:
                self.storage.set_session_state(buyer_id, STATE_HUMAN_HANDOFF, result.handoff_reason)
                self.storage.bump_unread(buyer_id, 1)
                self.storage.add_event(
                    "handoff_triggered",
                    buyer_id,
                    {"reason": result.handoff_reason, "merged_text": merged_text, "trace": result.graph_trace},
                )
                await self.notifier.notify_handoff_required(
                    buyer_label=self._buyer_label(session),
                    reason=result.handoff_reason,
                )
            elif result.approval_request:
                req = result.approval_request
                payload = dict(req.get("payload") or {})
                approval = self.storage.create_approval(
                    buyer_id=buyer_id,
                    action_type=str(req.get("action_type", "accept_aftersale")),
                    summary=str(req.get("summary", "")),
                    payload=payload,
                    thread_id=thread_id,
                    interrupt_id=result.interrupt_id,
                )
                self.storage.set_session_state(
                    buyer_id,
                    STATE_WAITING_APPROVAL,
                    f"待审批工单 #{approval['id']}：{approval['action_type']}",
                )
                self.storage.bump_unread(buyer_id, 1)
                self.storage.add_event(
                    "approval_created",
                    buyer_id,
                    {
                        "approval_id": approval["id"],
                        "thread_id": thread_id,
                        "interrupt_id": result.interrupt_id,
                        **req,
                    },
                )
                await self.notifier.notify_approval_required(
                    buyer_label=self._buyer_label(session),
                    summary=approval["summary"],
                    approval_id=approval["id"],
                    amount=float(payload.get("amount", 0) or 0),
                )

            await self._deliver_reply(
                buyer_id=buyer_id,
                role="ai",
                text=result.reply,
                channel=channel,
                tool_calls=result.tool_calls,
                graph_trace=result.graph_trace,
                latency_ms=latency_ms,
                model=result.model,
                usage=result.usage,
                intent=result.intent,
            )

    async def _deliver_reply(
        self,
        buyer_id: str,
        role: str,
        text: str,
        channel: str,
        tool_calls: list[dict[str, Any]] | None = None,
        graph_trace: list[str] | None = None,
        latency_ms: float = 0.0,
        model: str = "",
        usage: dict[str, Any] | None = None,
        intent: str = "",
    ) -> dict[str, Any]:
        msg = self.storage.add_message(
            buyer_id=buyer_id,
            role=role,
            content=text,
            tool_calls=tool_calls,
            graph_trace=graph_trace,
            latency_ms=latency_ms,
            channel=channel,
        )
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
                "intent": intent,
                "latency_ms": latency_ms,
                "usage": usage or {},
                "graph_trace": graph_trace or [],
                "tools": [t.get("tool", "") for t in (tool_calls or [])],
                "send_res": send_res,
            },
        )
        return msg

    async def staff_reply(self, buyer_id: str, text: str, auto_pause_ai: bool = True) -> dict[str, Any]:
        """
        人工客服在自研工作台直接给买家发消息：
        1. 默认开启 auto_pause_ai=True，自动暂停 AI 接管并取消挂起防抖，杜绝人机抢话；
        2. 同步将人工发言注入 LangGraph Checkpoint，确保交回 AI 后无缝衔接人工承诺。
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

        # 同步注入 LangGraph 线程记忆
        try:
            thread_id = self.storage.get_thread_id(buyer_id)
            await self.agent.inject_human_message(thread_id=thread_id, text=text)
        except Exception:
            pass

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

        if prev_state != STATE_AI_ACTIVE and state == STATE_AI_ACTIVE:
            try:
                await self.agent.inject_ai_resumed_marker(
                    thread_id=self.storage.get_thread_id(buyer_id), source="staff"
                )
            except Exception:
                pass
            if notify_buyer:
                notice = "人工客服已结束本次接待，已为您重新切换回智能客服小助手，随时可以继续咨询哦。"
                await self._deliver_reply(
                    buyer_id=buyer_id,
                    role="ai",
                    text=notice,
                    channel=prev["channel"],
                    model="state_machine",
                )
        return updated

    def reset_session(self, buyer_id: str, *, clear_long_term: bool = False) -> dict[str, Any]:
        """
        归档保存后清空指定买家对话上下文与待审批单，并递增 thread_epoch 切换全新 LangGraph 短期线程。
        clear_long_term=False：保留长期客观业务偏好（模拟老客复购）；
        clear_long_term=True ：同步清空长期记忆（模拟全新陌生客户）。
        """
        self._cancel_pending_debounce(buyer_id)
        res = self.storage.reset_session(buyer_id)
        cleared_memories = 0
        if clear_long_term:
            cleared_memories = self.agent.memory_store.clear_buyer(buyer_id)
        res["cleared_long_term_memories"] = cleared_memories
        self.storage.add_event(
            "session_reset",
            buyer_id,
            {
                "deleted_messages": res["deleted_messages"],
                "deleted_approvals": res["deleted_approvals"],
                "cleared_long_term_memories": cleared_memories,
                "new_thread_epoch": res["session"].get("thread_epoch"),
                "archive_file": res.get("archive_file", ""),
            },
        )
        return res

    async def staff_decide_approval(self, approval_id: int, decision: str, note: str = "") -> dict[str, Any]:
        """
        人工审批高危操作（基于 LangGraph 原生 Command(resume=...) 恢复执行）：
        - APPROVE ：恢复断点 -> 经沙箱幂等调用 accept_aftersale -> 通知买家 -> 恢复 AI_ACTIVE
        - REJECT  ：恢复断点 -> 经沙箱幂等调用 reject_aftersale -> 通知买家 -> 恢复 AI_ACTIVE
        - ESCALATE：撤销自动审批 -> 释放断点 -> 转入 HUMAN_HANDOFF 由人工直接与买家沟通
        """
        approval = self.storage.get_approval(approval_id)
        if not approval:
            raise ValueError(f"审批单 #{approval_id} 不存在")
        if approval["status"] != "PENDING":
            raise ValueError(f"审批单 #{approval_id} 已被处理（当前状态：{approval['status']}）")

        decision_upper = decision.upper()
        if decision_upper not in ("APPROVE", "REJECT", "ESCALATE"):
            raise ValueError("decision 仅支持 APPROVE / REJECT / ESCALATE")

        buyer_id = approval["buyer_id"]
        session = self.storage.ensure_session(buyer_id)
        payload = approval["payload"]
        as_id = str(payload.get("aftersale_order_id", ""))
        thread_id = approval.get("thread_id") or self.storage.get_thread_id(buyer_id)
        ctx = self._build_ctx(session)

        resumed_result = None
        if await self.agent.has_pending_interrupt(thread_id=thread_id):
            t0 = time.perf_counter()
            resumed_result = await self.agent.resume_interrupt(
                ctx=ctx,
                thread_id=thread_id,
                decision=decision_upper,
                note=note,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        else:
            latency_ms = 0.0

        if decision_upper == "ESCALATE":
            esc_reason = note or "人工撤销自动审批，转为人工直接沟通"
            updated = self.storage.decide_approval(approval_id, "ESCALATED", esc_reason)
            self.storage.set_session_state(buyer_id, STATE_HUMAN_HANDOFF, esc_reason)
            self.storage.clear_unread(buyer_id)
            reply_text = (
                resumed_result.reply
                if (resumed_result and resumed_result.reply)
                else "人工客服已接管您的售后申请，正在为您人工核实并直接沟通，请稍候。"
            )
            await self._deliver_reply(
                buyer_id=buyer_id,
                role="human_staff",
                text=reply_text,
                channel=session["channel"],
                tool_calls=resumed_result.tool_calls if resumed_result else [],
                graph_trace=resumed_result.graph_trace if resumed_result else ["hitl_escalated"],
                latency_ms=latency_ms,
                model="langgraph_hitl",
            )
            self.storage.add_event(
                "approval_decided",
                buyer_id,
                {"approval_id": approval_id, "decision": "ESCALATE", "reason": esc_reason},
            )
            return updated or {}

        # APPROVE / REJECT
        if resumed_result is not None:
            reply_text = resumed_result.reply
            tool_calls = resumed_result.tool_calls
            graph_trace = resumed_result.graph_trace
            status_label = "APPROVED" if decision_upper == "APPROVE" else "REJECTED"
            default_note = "人工审核通过（LangGraph Command Resume）" if decision_upper == "APPROVE" else "不符合当前退款条件"
            updated = self.storage.decide_approval(approval_id, status_label, note or default_note)
        else:
            # 兜底兼容历史无 Checkpoint 断点工单
            if decision_upper == "APPROVE":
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
                tool_calls = [{"tool": "reject_aftersale", "args": {"aftersale_order_id": as_id, "reason": reject_reason}, "result": api_res}]
            graph_trace = ["approval_legacy_fallback"]

        self.storage.set_session_state(buyer_id, STATE_AI_ACTIVE, "")
        self.storage.clear_unread(buyer_id)
        await self._deliver_reply(
            buyer_id=buyer_id,
            role="human_staff",
            text=reply_text,
            channel=session["channel"],
            tool_calls=tool_calls,
            graph_trace=graph_trace,
            latency_ms=latency_ms,
            model="langgraph_hitl",
        )
        self.storage.add_event(
            "approval_decided",
            buyer_id,
            {"approval_id": approval_id, "decision": decision_upper, "thread_id": thread_id},
        )
        return updated or {}
