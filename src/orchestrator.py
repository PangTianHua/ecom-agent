import asyncio
import json
import time
import uuid
from typing import Any

from src.agent import BuyerRuntimeContext, CardPayload, LangGraphEcomAgent
from src.agent.compliance import ProductComplianceChecker
from src.agent.memory import extract_booking_fields
from src.agent.product_kb_sync import remove_product_from_rag, sync_product_to_rag
from src.channels.base import ChannelAdapter
from src.notifier import StaffNotifier
from src.storage import (
    STATE_AI_ACTIVE,
    STATE_HUMAN_HANDOFF,
    STATE_WAITING_APPROVAL,
    Storage,
)


def parse_wechat_audit_info(audit_info_raw: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """解析微信小店 ProductSpuAudit.audit_info（JSON 字符串或 dict），提取字段级驳回原因。"""
    parsed: dict[str, Any] = {}
    if isinstance(audit_info_raw, dict):
        parsed = dict(audit_info_raw)
    elif isinstance(audit_info_raw, str):
        raw_s = audit_info_raw.strip()
        if raw_s.startswith("{") or raw_s.startswith("["):
            try:
                loaded = json.loads(raw_s)
                if isinstance(loaded, dict):
                    parsed = loaded
            except Exception:
                return ([], {})
    if not parsed:
        return ([], {})

    busi = parsed.get("busi_audit_info") if isinstance(parsed.get("busi_audit_info"), dict) else {}
    item_list = busi.get("item_list") if isinstance(busi.get("item_list"), list) else []
    failed_items: list[dict[str, Any]] = []
    for item in item_list:
        if not isinstance(item, dict):
            continue
        field = str(item.get("busi_show_field_api") or "").strip()
        reasons: list[str] = []
        for mr in item.get("multi_failed_reasons") or []:
            if isinstance(mr, dict):
                r_txt = str(mr.get("audit_reason") or "").strip()
                if r_txt and r_txt not in reasons:
                    reasons.append(r_txt)
        flags = list(item.get("applicable_strategy_flag_list") or [])
        if field or reasons or flags:
            failed_items.append(
                {
                    "field": field,
                    "reasons": reasons,
                    "applicable_strategy_flag_list": flags,
                }
            )
    return (failed_items, parsed)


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
        "转智能客服",
        "切回智能客服",
        "恢复智能客服",
        "退出人工",
        "结束人工",
    )
    RESUME_AI_NEGATIONS = ("不", "别", "勿", "没用", "太笨", "傻", "垃圾", "讨厌", "烦", "闭嘴", "滚", "差")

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
        if any(neg in compact for neg in cls.RESUME_AI_NEGATIONS):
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
        self._seen_ops_events: dict[str, float] = {}
        self._pending_texts: dict[str, list[str]] = {}
        self._pending_cards: dict[str, CardPayload] = {}
        self._debounce_tasks: dict[str, asyncio.Task[None]] = {}
        self._buyer_locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, buyer_id: str) -> asyncio.Lock:
        if len(self._buyer_locks) > 500:
            stale = [k for k, lk in self._buyer_locks.items() if k != buyer_id and not lk.locked()]
            for k in stale[:250]:
                self._buyer_locks.pop(k, None)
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
        # 服务重启后回查 SQLite 持久化 msg_id，防止微信超时重试触发重复回复
        if self.storage.has_msg_id(msg_id):
            self._seen_msg_ids[msg_id] = now
            return True
        if len(self._seen_msg_ids) > 10000:
            self._seen_msg_ids.clear()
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
        saved_buyer_msg = self.storage.add_message(
            buyer_id=buyer_id,
            role="buyer",
            content=text,
            msg_id=msg_id,
            channel=channel,
        )

        # 自动沉淀/增量合并结构化上门预约与定制报价草稿单（零 LLM 额外消耗，绝不存门牌号/手机号）
        try:
            existing_draft = self.storage.get_active_draft_booking(buyer_id)
            booking_fields = extract_booking_fields(text, has_existing_draft=existing_draft is not None)
            if booking_fields:
                draft = self.storage.upsert_booking_draft(
                    buyer_id,
                    booking_fields,
                    source_msg_id=int(saved_buyer_msg.get("id") or 0),
                )
                self.storage.add_event(
                    "booking_draft_updated",
                    buyer_id,
                    {
                        "booking_id": draft["id"],
                        "service_type": draft["service_type"],
                        "house_area": draft["house_area"],
                        "house_type": draft["house_type"],
                        "district": draft["district"],
                        "preferred_time": draft["preferred_time"],
                    },
                )
        except Exception:
            pass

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
            # 人工接管期间买家的补充发言同步写入 Checkpoint，切回 AI 后无单边上下文盲区
            try:
                await self.agent.inject_buyer_message(
                    thread_id=self.storage.get_thread_id(buyer_id),
                    text=text,
                )
            except Exception:
                pass
            self.storage.add_event(
                "handoff_message_routed",
                buyer_id,
                {"channel": channel, "text": text, "state": STATE_HUMAN_HANDOFF},
            )
            # 人工接管期间收到买家图片时，尝试补充 AI 看图摘要一并推送飞书，避免手机端看不到图
            forward_text = text
            if card is not None and card.card_type == "image":
                vision_summary = (card.vision_summary or "").strip()
                if not vision_summary and self.agent.image_analyzer.enabled:
                    try:
                        img_bytes: bytes | None = None
                        mime_type = "image/jpeg"
                        if card.media_id and hasattr(self.adapter, "download_media"):
                            dl = await self.adapter.download_media(card.media_id)
                            if dl:
                                img_bytes, mime_type = dl
                        vr = await self.agent.image_analyzer.analyze(
                            pic_url=card.pic_url,
                            image_bytes=img_bytes,
                            mime_type=mime_type,
                            user_hint=text,
                        )
                        if vr.ok and vr.summary:
                            vision_summary = vr.summary.strip()
                    except Exception:
                        vision_summary = ""
                if vision_summary:
                    forward_text = f"{text}\n【AI看图摘要】{vision_summary}"
                elif card.pic_url:
                    forward_text = f"{text}\n图片链接：{card.pic_url}"

            # 人工接管期间，实时将微信买家新消息转发至飞书，支持直接引用回复直达微信
            await self.notifier.notify_handoff_buyer_message(
                buyer_id=buyer_id,
                buyer_label=self._buyer_label(session),
                text=forward_text,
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
                    buyer_id=buyer_id,
                    buyer_text=text,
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
        finally:
            cur = self._debounce_tasks.get(buyer_id)
            if cur is asyncio.current_task():
                self._debounce_tasks.pop(buyer_id, None)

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
                self.storage.bump_unread(buyer_id, 1)
                return

            start_epoch = int(session.get("thread_epoch") or 1)
            thread_id = self.storage.get_thread_id(buyer_id)
            ctx = self._build_ctx(session, channel=channel, card=card)
            t0 = time.perf_counter()
            result = await self.agent.invoke_turn(ctx=ctx, user_text=merged_text, thread_id=thread_id)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

            # 推理结束后二次核对会话状态与线程版本，若期间已被人工接管或重置则静默放弃发回复
            latest_session = self.storage.get_session(buyer_id)
            if (
                not latest_session
                or latest_session["state"] != STATE_AI_ACTIVE
                or int(latest_session.get("thread_epoch") or 1) != start_epoch
            ):
                return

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
                    buyer_id=buyer_id,
                    buyer_text=merged_text,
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
                    buyer_id=buyer_id,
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
        人工客服在自研工作台直接给买家发消息（受单买家锁保护）：
        1. 默认开启 auto_pause_ai=True，自动暂停 AI 接管并取消挂起防抖，杜绝人机抢话；
        2. 若不存在挂起中的 HITL interrupt，则同步写入 LangGraph Checkpoint（挂起期跳过，防止破坏断点配对）。
        """
        async with self._get_lock(buyer_id):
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
        """人工手动接管或一键恢复 AI 托管（受单买家锁保护；若从 WAITING_APPROVAL 切出则先安全释放挂起断点）"""
        async with self._get_lock(buyer_id):
            prev = self.storage.ensure_session(buyer_id)
            prev_state = prev["state"]
            if state == STATE_HUMAN_HANDOFF:
                self._cancel_pending_debounce(buyer_id)

            # 关键防线：从 WAITING_APPROVAL 切出时先通过 Command(resume=ESCALATE) 释放冻结断点，杜绝悬挂 tool_calls 致永久 400
            if prev_state == STATE_WAITING_APPROVAL and state != STATE_WAITING_APPROVAL:
                pending_apps = self.storage.list_approvals(status="PENDING", buyer_id=buyer_id)
                for pa in pending_apps:
                    t_id = pa.get("thread_id") or self.storage.get_thread_id(buyer_id)
                    try:
                        if await self.agent.has_pending_interrupt(thread_id=t_id):
                            await self.agent.resume_interrupt(
                                ctx=self._build_ctx(prev),
                                thread_id=t_id,
                                decision="ESCALATE",
                                note=reason or "人工手动切换会话状态，自动关闭挂起审批",
                            )
                    except Exception:
                        pass
                    self.storage.decide_approval(pa["id"], "ESCALATED", reason or "人工手动切换会话状态")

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
        人工审批高危操作（原子抢占 PROCESSING + 单买家锁 + LangGraph 原生 Command(resume=...) 恢复执行）：
        - 彻底防止并发双击导致二次退款；
        - 若微信写接口失败则拒绝向买家谎报“审核通过”，自动转人工或回退待审。
        """
        pre_check = self.storage.get_approval(approval_id)
        if not pre_check:
            raise ValueError(f"审批单 #{approval_id} 不存在")
        if pre_check["status"] != "PENDING":
            raise ValueError(f"审批单 #{approval_id} 已被处理（当前状态：{pre_check['status']}）")

        decision_upper = decision.upper()
        if decision_upper not in ("APPROVE", "REJECT", "ESCALATE"):
            raise ValueError("decision 仅支持 APPROVE / REJECT / ESCALATE")

        buyer_id = pre_check["buyer_id"]
        async with self._get_lock(buyer_id):
            # 原子状态抢占：仅 1 个并发请求能从 PENDING 抢到 PROCESSING
            approval = self.storage.claim_approval_for_processing(approval_id)
            if not approval:
                raise ValueError(f"审批单 #{approval_id} 正在处理或已被处理，请勿重复提交")

            session = self.storage.ensure_session(buyer_id)
            payload = approval["payload"]
            as_id = str(payload.get("aftersale_order_id", ""))
            thread_id = approval.get("thread_id") or self.storage.get_thread_id(buyer_id)
            ctx = self._build_ctx(session)

            resumed_result = None
            try:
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
            except Exception as exc:
                self.storage.revert_approval_to_pending(approval_id, f"审批恢复异常: {exc}")
                raise ValueError(f"审批恢复失败：{exc}") from exc

            # 若 APPROVE/REJECT 在图内调用微信写接口失败，严禁标为 APPROVED 或向买家发假成功通知
            if resumed_result is not None and decision_upper in ("APPROVE", "REJECT") and resumed_result.handoff_reason:
                fail_reason = resumed_result.handoff_reason
                updated = self.storage.decide_approval(approval_id, "FAILED", fail_reason)
                self.storage.set_session_state(buyer_id, STATE_HUMAN_HANDOFF, fail_reason)
                self.storage.add_event(
                    "approval_exec_failed",
                    buyer_id,
                    {"approval_id": approval_id, "decision": decision_upper, "reason": fail_reason},
                )
                return updated or {}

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

            # APPROVE / REJECT 成功闭环
            if resumed_result is not None:
                reply_text = resumed_result.reply
                tool_calls = resumed_result.tool_calls
                graph_trace = resumed_result.graph_trace
                status_label = "APPROVED" if decision_upper == "APPROVE" else "REJECTED"
                default_note = "人工审核通过（LangGraph Command Resume）" if decision_upper == "APPROVE" else "不符合当前退款条件"
                updated = self.storage.decide_approval(approval_id, status_label, note or default_note)
            else:
                try:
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
                        tool_calls = [
                            {
                                "tool": "reject_aftersale",
                                "args": {"aftersale_order_id": as_id, "reason": reject_reason},
                                "result": api_res,
                            }
                        ]
                except Exception as exc:
                    self.storage.revert_approval_to_pending(approval_id, f"接口调用失败: {exc}")
                    raise ValueError(f"调用平台售后接口失败：{exc}") from exc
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

    async def staff_update_booking(
        self,
        booking_id: int,
        *,
        status: str | None = None,
        service_type: str | None = None,
        house_area: str | None = None,
        house_type: str | None = None,
        district: str | None = None,
        preferred_time: str | None = None,
        special_notes: str | None = None,
        staff_quote: str | None = None,
        staff_note: str | None = None,
        notify_buyer: bool = False,
    ) -> dict[str, Any]:
        """人工客服在工作台更新/确认上门预约单与报价，并可选一键通知买家且同步写入 AI 上下文记忆"""
        updated = self.storage.update_booking(
            booking_id,
            status=status,
            service_type=service_type,
            house_area=house_area,
            house_type=house_type,
            district=district,
            preferred_time=preferred_time,
            special_notes=special_notes,
            staff_quote=staff_quote,
            staff_note=staff_note,
        )
        if not updated:
            raise ValueError(f"预约单 #{booking_id} 不存在")

        buyer_id = updated["buyer_id"]
        self.storage.add_event(
            "booking_updated_by_staff",
            buyer_id,
            {
                "booking_id": booking_id,
                "status": updated["status"],
                "staff_quote": updated["staff_quote"],
                "preferred_time": updated["preferred_time"],
                "notify_buyer": notify_buyer,
            },
        )

        if notify_buyer:
            parts = [f"服务项目：{updated['service_type']}"]
            if updated.get("district"):
                parts.append(f"区域：{updated['district']}")
            if updated.get("house_type") or updated.get("house_area"):
                parts.append(f"户型面积：{' '.join(x for x in (updated.get('house_type'), updated.get('house_area')) if x)}")
            if updated.get("preferred_time"):
                parts.append(f"预约时间：{updated['preferred_time']}")
            if updated.get("special_notes"):
                parts.append(f"附加需求：{updated['special_notes']}")
            if updated.get("staff_quote"):
                parts.append(f"人工核算报价：{updated['staff_quote']}")
            if updated.get("staff_note"):
                parts.append(f"备注说明：{updated['staff_note']}")

            status_prefix = {
                "CONFIRMED": "您好，人工客服已为您确认上门预约与报价信息：",
                "COMPLETED": "您好，您的上门服务预约单已标记为完成：",
                "CANCELLED": "您好，您的上门服务预约单已取消：",
            }.get(updated["status"], "您好，人工客服已为您更新预约信息：")
            msg_text = status_prefix + "\n" + "；".join(parts) + "。如有调整随时告诉我们～"
            await self.staff_reply(buyer_id, msg_text, auto_pause_ai=False)

        return updated

    # ---- 商家商品运营助手（staff/admin 专属独立会话，支持飞书私聊与管理台双入口）----

    def _staff_imgs_key(self, staff_id: str) -> str:
        return f"staff_staged_imgs:{(staff_id or 'admin').strip()}"

    def _staff_epoch_key(self, staff_id: str) -> str:
        return f"staff_ops_epoch:{(staff_id or 'admin').strip()}"

    def get_staff_staged_images(self, staff_id: str = "admin") -> list[str]:
        raw = self.storage.get_setting(self._staff_imgs_key(staff_id), "[]")
        try:
            items = json.loads(raw)
            if isinstance(items, list):
                return [str(u).strip() for u in items if str(u).strip()]
        except Exception:
            pass
        return []

    def _save_staff_staged_images(self, urls: list[str], staff_id: str = "admin") -> list[str]:
        dedup: list[str] = []
        for u in urls:
            su = str(u).strip()
            if su and su not in dedup:
                dedup.append(su)
        dedup = dedup[:9]
        self.storage.set_setting(self._staff_imgs_key(staff_id), json.dumps(dedup, ensure_ascii=False))
        return dedup

    def clear_staff_staged_images(self, staff_id: str = "admin") -> int:
        old = self.get_staff_staged_images(staff_id)
        self._save_staff_staged_images([], staff_id=staff_id)
        return len(old)

    def reset_staff_ops(self, staff_id: str = "admin", clear_images: bool = True) -> dict[str, Any]:
        sid = (staff_id or "admin").strip()
        cur_epoch = int(self.storage.get_setting(self._staff_epoch_key(sid), "1") or "1")
        new_epoch = cur_epoch + 1
        self.storage.set_setting(self._staff_epoch_key(sid), str(new_epoch))
        cleared = self.clear_staff_staged_images(sid) if clear_images else 0
        self.storage.add_event("staff_ops_reset", f"staff_ops:{sid}", {"epoch": new_epoch, "cleared_images": cleared})
        return {"ok": True, "epoch": new_epoch, "cleared_images": cleared, "staged_images": self.get_staff_staged_images(sid)}

    async def upload_staff_product_image(
        self,
        image_bytes: bytes,
        filename: str = "product.png",
        staff_id: str = "admin",
    ) -> dict[str, Any]:
        sid = (staff_id or "admin").strip()
        res = await self.adapter.upload_product_image(image_bytes, filename=filename)
        if not res.get("ok"):
            return res
        img_url = str(res.get("img_url") or "")
        staged = self._save_staff_staged_images(self.get_staff_staged_images(sid) + [img_url], staff_id=sid)
        self.storage.add_event(
            "staff_image_uploaded",
            f"staff_ops:{sid}",
            {"img_url": img_url, "filename": filename, "total_staged": len(staged)},
        )
        res["staged_images"] = staged
        res["staged_count"] = len(staged)
        return res

    async def handle_staff_ops_message(
        self,
        text: str,
        *,
        staff_id: str = "admin",
        channel: str = "web_admin",
        quoted_alert: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """商家管理员自然语言运营通道（支持商品查询、一步上下架、多轮补全追问新建发布商品、飞书预警卡片上下文注入）"""
        sid = (staff_id or "admin").strip()
        actor_key = f"staff_ops:{sid}"
        async with self._get_lock(actor_key):
            epoch = int(self.storage.get_setting(self._staff_epoch_key(sid), "1") or "1")
            thread_id = f"{actor_key}:e{epoch}"
            staged = self.get_staff_staged_images(sid)
            ctx = BuyerRuntimeContext(
                buyer_id=actor_key,
                channel=channel,
                actor_role="staff",
                session_remark="管理员运营助手",
                trace_id=uuid.uuid4().hex[:12],
                staged_images=tuple(staged),
            )
            raw_text = text.strip()
            effective_text = raw_text
            if quoted_alert:
                q_title = str(quoted_alert.get("title") or "").strip()
                q_body = str(quoted_alert.get("body") or "").strip()[:900]
                effective_text = (
                    f"【管理员引用的飞书预警卡片】\n标题：{q_title}\n内容：{q_body}\n\n"
                    f"【管理员指令】{raw_text}"
                )
            elif channel == "feishu":
                recent_alerts = self.storage.list_recent_feishu_ops_alerts(limit=3, max_age_hours=24.0)
                chosen = next((a for a in recent_alerts if a.get("kind") == "ops_alert"), None) or (
                    recent_alerts[0] if recent_alerts else None
                )
                if chosen:
                    c_time = str(chosen.get("created_at") or "")
                    c_title = str(chosen.get("title") or "").strip()
                    c_body = str(chosen.get("body") or "").strip()[:700]
                    effective_text = (
                        f"【系统最近推送给管理员的飞书预警（供指代消解，如「这些警告/它们」）】\n"
                        f"时间：{c_time}｜标题：{c_title}\n{c_body}\n\n"
                        f"【管理员指令】{raw_text}"
                    )

            t0 = time.perf_counter()
            result = await self.agent.invoke_turn(
                thread_id=thread_id,
                user_text=effective_text,
                ctx=ctx,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            usage = result.usage or {}
            if usage.get("total_tokens", 0) > 0:
                self.storage.record_daily_usage(
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    total_tokens=int(usage.get("total_tokens", 0)),
                )

            # 若本轮成功新建商品，自动清空已用暂存图片池，避免下个新品串图
            created_ok = any(
                tc.get("tool") == "staff_create_product"
                and tc.get("status") == "ok"
                and ('"ok": true' in str(tc.get("result_preview") or "").lower() or "'ok': true" in str(tc.get("result_preview") or "").lower())
                for tc in (result.tool_calls or [])
            )
            if created_ok and staged:
                self.clear_staff_staged_images(sid)

            self.storage.add_event(
                "staff_ops_turn",
                actor_key,
                {
                    "channel": channel,
                    "text_preview": text.strip()[:120],
                    "tools": [t.get("tool", "") for t in (result.tool_calls or [])],
                    "latency_ms": latency_ms,
                    "model": result.model,
                },
            )
            return {
                "reply": result.reply,
                "tool_calls": result.tool_calls,
                "graph_trace": result.graph_trace,
                "auto_compacted": any(str(x).startswith("auto_compact(") for x in (result.graph_trace or [])),
                "latency_ms": latency_ms,
                "model": result.model,
                "usage": usage,
                "staged_images": self.get_staff_staged_images(sid),
                "created_cleared_stage": created_ok,
            }

    async def get_staff_context_stats(self, staff_id: str = "admin") -> dict[str, Any]:
        sid = (staff_id or "admin").strip()
        epoch = int(self.storage.get_setting(self._staff_epoch_key(sid), "1") or "1")
        return await self.agent.get_staff_context_stats(thread_id=f"staff_ops:{sid}:e{epoch}")

    async def compact_staff_context(self, staff_id: str = "admin", reason: str = "管理员主动触发压缩") -> dict[str, Any]:
        sid = (staff_id or "admin").strip()
        epoch = int(self.storage.get_setting(self._staff_epoch_key(sid), "1") or "1")
        res = await self.agent.compact_staff_thread(
            thread_id=f"staff_ops:{sid}:e{epoch}",
            staff_id=sid,
            keep_recent_turns=2,
            reason=reason,
        )
        self.storage.add_event(
            "staff_context_compacted",
            f"staff_ops:{sid}",
            {
                "compacted": res.get("compacted"),
                "before_tokens": res.get("before_tokens", res.get("estimated_tokens", 0)),
                "after_tokens": res.get("after_tokens", 0),
                "distilled_count": res.get("distilled_count", 0),
            },
        )
        return res

    async def handle_staff_image_message(
        self,
        image_bytes: bytes,
        filename: str = "feishu.jpg",
        staff_id: str = "admin",
        channel: str = "feishu",
    ) -> dict[str, Any]:
        """飞书管理员发图智能分流：商品主图自动上传微信图床；审核/售后/数据截图直进 Boss LLM 视觉分析处理。"""
        sid = (staff_id or "admin").strip()
        triage = await self.agent.image_analyzer.classify_staff_image(image_bytes=image_bytes)
        kind = str(triage.get("image_kind") or "product_photo")
        if kind == "product_photo":
            up = await self.upload_staff_product_image(image_bytes, filename=filename, staff_id=sid)
            up["mode"] = "staged_product_photo"
            up["image_kind"] = kind
            return up

        summary = str(triage.get("summary") or "收到管理员截图").strip()
        extracted = str(triage.get("extracted_text") or "").strip()
        prompt_text = (
            f"【管理员发送了一张截图（分类：{kind}）】\n"
            f"画面摘要：{summary}\n"
            f"提取关键文字：{extracted or '无'}\n\n"
            "请结合店铺实时状态直接分析并给出处理方案；如果识别出明确的审核失败商品ID、订单号或报错，"
            "请主动调用对应诊断/查询工具核实并汇报。"
        )
        ops_res = await self.handle_staff_ops_message(prompt_text, staff_id=sid, channel=channel)
        ops_res["mode"] = "vision_analyzed"
        ops_res["image_kind"] = kind
        ops_res["vision_summary"] = summary
        return ops_res

    # ---- 微信小店主动运营事件中心（审核结果、异常下架、纠纷投诉、待处理售后）----

    _COMPLAINT_STATUS_MAP: dict[int, str] = {
        100: "待商家处理纠纷",
        101: "待平台客服处理",
        102: "已取消客服介入",
        103: "平台客服处理中",
        104: "待用户补充凭证",
        105: "用户已补充凭证",
        106: "待商家补充凭证",
        107: "商家已补充凭证",
        108: "待双方补充凭证",
        109: "双方补充凭证超时",
        110: "待商家确认",
        111: "商家申诉中",
        112: "调解完成",
        113: "客服核实中",
        114: "重新退款中",
        115: "退款核实完成",
        116: "调解关闭",
        305: "用户补充凭证超时",
        307: "商家补充凭证超时",
    }

    _AFTERSALE_ACTION_STATUS_MAP: dict[str, str] = {
        "MERCHANT_PROCESSING": "待商家审核售后申请",
        "MERCHANT_WAIT_RECEIPT": "买家已退货寄出，待商家确认收货",
        "MERCHANT_OVERDUE_REFUND": "商家审核超时，请立即处理",
        "WAIT_PACKAGE_INTERCEPT": "待商家拦截快递包裹",
    }

    _LISTING_ALERT_STATUS_MAP: dict[int, str] = {
        13: "系统违规下架",
        14: "保证金不足下架",
        15: "品牌过期下架",
        20: "商品封禁下架",
    }

    def _is_duplicate_ops_event(self, dedup_key: str) -> bool:
        now = time.time()
        if len(self._seen_ops_events) > 500:
            expired = [k for k, ts in self._seen_ops_events.items() if now - ts > self.DEDUP_TTL_SECONDS]
            for k in expired:
                self._seen_ops_events.pop(k, None)
        ts = self._seen_ops_events.get(dedup_key)
        if ts is not None and now - ts <= self.DEDUP_TTL_SECONDS:
            return True
        self._seen_ops_events[dedup_key] = now
        return False

    async def handle_wechat_ops_event(self, event_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        """处理微信小店主动回调的运营事件（去重防重放、刷新缓存、同步RAG、推飞书预警卡片）"""
        create_time = str(payload.get("CreateTime") or payload.get("create_time") or "")

        if event_name == "product_spu_audit":
            info = payload.get("ProductSpuAudit") if isinstance(payload.get("ProductSpuAudit"), dict) else payload
            pid = str(info.get("product_id") or "").strip()
            status = int(info.get("status", 0) or 0)
            dedup_key = f"audit:{pid}:{status}:{create_time}"
            if self._is_duplicate_ops_event(dedup_key):
                return {"handled": False, "duplicate": True, "event": event_name}

            if hasattr(self.adapter, "_invalidate_product_caches"):
                self.adapter._invalidate_product_caches(pid or None)

            reason = str(info.get("reason") or "").strip()
            audit_info_raw = info.get("audit_info")
            if status == 3:
                detail = await self.adapter.get_product_detail(pid, data_type=3) if pid else {}
                rag_res = await sync_product_to_rag(self.agent.rag, detail) if detail else {"synced": False}
                name = str((detail or {}).get("name") or pid)
                if pid:
                    self.storage.mark_product_audit_remediated(pid)
                    self.storage.add_product_audit_record(
                        product_id=pid,
                        event_type="product_spu_audit",
                        status=3,
                        reason="审核通过",
                        remediated=True,
                    )
                self.storage.add_event("wechat_product_audit_passed", pid or "wechat", {"product_id": pid, "name": name, "rag_sync": rag_res})
                await self.notifier.notify_ops_event(
                    kind="ops_ok",
                    title=f"商品审核通过 · {name}",
                    body=f"**商品ID**：`{pid}`\n**状态**：审核通过（已同步客服知识库）",
                    extra={"product_id": pid},
                )
                return {"handled": True, "event": event_name, "status": status, "product_id": pid}

            if status == 2:
                failed_items, parsed_audit_info = parse_wechat_audit_info(audit_info_raw)
                merged_reasons: list[str] = []
                if reason:
                    merged_reasons.append(reason)
                for fi in failed_items:
                    for r_txt in fi.get("reasons") or []:
                        if r_txt and r_txt not in merged_reasons:
                            merged_reasons.append(r_txt)
                raw_fallback = str(audit_info_raw or "").strip() if not parsed_audit_info else ""
                reason_text = "；".join(merged_reasons) or raw_fallback or "未提供具体驳回原因"
                fix_hint = ProductComplianceChecker.suggest_audit_reject_fix(reason_text)
                if pid:
                    self.storage.add_product_audit_record(
                        product_id=pid,
                        event_type="product_spu_audit",
                        status=2,
                        reason=reason_text,
                        failed_items=failed_items,
                        raw_audit_info=parsed_audit_info,
                        fix_hint=fix_hint,
                        remediated=False,
                    )
                self.storage.add_event(
                    "wechat_product_audit_rejected",
                    pid or "wechat",
                    {"product_id": pid, "reason": reason_text, "failed_items": failed_items},
                )
                fields_line = ""
                fields_list = [fi["field"] for fi in failed_items if fi.get("field")]
                if fields_list:
                    fields_line = f"**驳回字段**：`{', '.join(fields_list)}`\n"
                await self.notifier.notify_ops_event(
                    kind="ops_alert",
                    title=f"商品审核被驳回 · {pid}",
                    body=(
                        f"**商品ID**：`{pid}`\n"
                        f"{fields_line}"
                        f"**驳回原因**：{reason_text}\n"
                        f"**整改建议**：{fix_hint}\n\n"
                        f"💡 可直接回复：`诊断并修复审核失败商品 {pid}` 让运营助手自动排查并改稿提审"
                    ),
                    extra={"product_id": pid},
                )
                return {"handled": True, "event": event_name, "status": status, "product_id": pid}

            if status == 4:
                self.storage.add_event("wechat_product_audit_cancelled", pid or "wechat", {"product_id": pid})
                await self.notifier.notify_ops_event(
                    kind="ops_info",
                    title=f"商品审核已撤回 · {pid}",
                    body=f"**商品ID**：`{pid}` 已撤回审核，恢复为草稿编辑态。",
                    extra={"product_id": pid},
                )
                return {"handled": True, "event": event_name, "status": status, "product_id": pid}
            return {"handled": True, "event": event_name, "status": status, "product_id": pid}

        if event_name == "product_spu_listing":
            info = payload.get("ProductSpuListing") if isinstance(payload.get("ProductSpuListing"), dict) else payload
            pid = str(info.get("product_id") or "").strip()
            status = int(info.get("status", 0) or 0)
            dedup_key = f"listing:{pid}:{status}:{create_time}"
            if self._is_duplicate_ops_event(dedup_key):
                return {"handled": False, "duplicate": True, "event": event_name}

            if hasattr(self.adapter, "_invalidate_product_caches"):
                self.adapter._invalidate_product_caches(pid or None)

            reason = str(info.get("reason") or "").strip()
            if status in self._LISTING_ALERT_STATUS_MAP:
                status_label = self._LISTING_ALERT_STATUS_MAP[status]
                await remove_product_from_rag(self.agent.rag, pid)
                if pid:
                    self.storage.add_product_audit_record(
                        product_id=pid,
                        event_type="product_spu_listing",
                        status=status,
                        reason=reason or status_label,
                        fix_hint=ProductComplianceChecker.suggest_audit_reject_fix(reason or status_label),
                        remediated=False,
                    )
                self.storage.add_event(
                    "wechat_product_platform_delisted",
                    pid or "wechat",
                    {"product_id": pid, "status": status, "status_label": status_label, "reason": reason},
                )
                await self.notifier.notify_ops_event(
                    kind="ops_alert",
                    title=f"商品异常下架预警 · {pid}",
                    body=(
                        f"**商品ID**：`{pid}`\n"
                        f"**下架类型**：{status_label}（status={status}）\n"
                        f"**平台原因**：{reason or '请登录微信小店后台查看详情'}\n"
                        "已自动从客服知识库下线该商品，避免买家误购。"
                    ),
                    extra={"product_id": pid, "status": status},
                )
                return {"handled": True, "event": event_name, "status": status, "product_id": pid}

            if status == 5:
                detail = await self.adapter.get_product_detail(pid, data_type=3) if pid else {}
                if detail:
                    await sync_product_to_rag(self.agent.rag, detail)
                self.storage.add_event("wechat_product_listed", pid or "wechat", {"product_id": pid})
                return {"handled": True, "event": event_name, "status": status, "product_id": pid}

            if status == 11:
                await remove_product_from_rag(self.agent.rag, pid)
                self.storage.add_event("wechat_product_delisted", pid or "wechat", {"product_id": pid})
                return {"handled": True, "event": event_name, "status": status, "product_id": pid}
            return {"handled": True, "event": event_name, "status": status, "product_id": pid}

        if event_name == "channels_ec_complaint_update":
            info = payload.get("finder_shop_complaint") if isinstance(payload.get("finder_shop_complaint"), dict) else payload
            cid = str(info.get("complaint_id") or "").strip()
            c_status = int(info.get("complaint_status", 0) or 0)
            oid = str(info.get("order_id") or "").strip()
            as_id = str(info.get("after_sale_order_id") or "").strip()
            dedup_key = f"complaint:{cid}:{c_status}:{create_time}"
            if self._is_duplicate_ops_event(dedup_key):
                return {"handled": False, "duplicate": True, "event": event_name}

            status_text = self._COMPLAINT_STATUS_MAP.get(c_status, f"纠纷状态({c_status})")
            self.storage.add_event(
                "wechat_complaint_update",
                oid or cid or "wechat",
                {"complaint_id": cid, "complaint_status": c_status, "status_text": status_text, "order_id": oid, "after_sale_order_id": as_id},
            )
            kind = "ops_info" if c_status in (112, 116) else "ops_alert"
            await self.notifier.notify_ops_event(
                kind=kind,
                title=f"微信小店纠纷通知 · {status_text}",
                body=(
                    f"**纠纷单号**：`{cid or '未知'}`\n"
                    f"**当前状态**：{status_text}（{c_status}）\n"
                    f"**关联订单**：`{oid or '无'}`" + (f" ｜ **售后单**：`{as_id}`" if as_id else "")
                ),
                extra={"complaint_id": cid, "order_id": oid},
            )
            return {"handled": True, "event": event_name, "complaint_id": cid, "complaint_status": c_status}

        if event_name == "channels_ec_aftersale_update":
            info = (
                payload.get("finder_shop_aftersale_status_update")
                if isinstance(payload.get("finder_shop_aftersale_status_update"), dict)
                else payload
            )
            as_id = str(info.get("after_sale_order_id") or "").strip()
            oid = str(info.get("order_id") or "").strip()
            status = str(info.get("status") or "").strip()
            dedup_key = f"aftersale:{as_id}:{status}:{create_time}"
            if self._is_duplicate_ops_event(dedup_key):
                return {"handled": False, "duplicate": True, "event": event_name}

            self.storage.add_event(
                "wechat_aftersale_update",
                oid or as_id or "wechat",
                {"after_sale_order_id": as_id, "order_id": oid, "status": status},
            )
            if status in self._AFTERSALE_ACTION_STATUS_MAP:
                status_text = self._AFTERSALE_ACTION_STATUS_MAP[status]
                await self.notifier.notify_ops_event(
                    kind="ops_alert",
                    title=f"售后待处理提醒 · {status_text}",
                    body=(
                        f"**售后单号**：`{as_id or '未知'}`\n"
                        f"**关联订单**：`{oid or '无'}`\n"
                        f"**状态说明**：{status_text}（`{status}`）"
                    ),
                    extra={"after_sale_order_id": as_id, "order_id": oid},
                )
            return {"handled": True, "event": event_name, "after_sale_order_id": as_id, "status": status}

        return {"handled": False, "event": event_name}
