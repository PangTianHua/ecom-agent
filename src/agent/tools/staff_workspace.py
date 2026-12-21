from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from pydantic import BaseModel, Field

from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.staff_memory import StaffRagMemoryStore
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.rag import LocalKnowledgeRAG

if TYPE_CHECKING:
    from src.storage import Storage

STATE_AI_ACTIVE = "AI_ACTIVE"
STATE_HUMAN_HANDOFF = "HUMAN_HANDOFF"


@dataclass
class StaffActionHooks:
    """由 orchestrator / app 注入的商家动作回调，使飞书 Boss Agent 真正打通全站闭环。"""

    reply_to_buyer: Callable[..., Any] | None = None
    set_session_state: Callable[..., Any] | None = None
    decide_approval: Callable[..., Any] | None = None
    confirm_booking: Callable[..., Any] | None = None
    compact_context: Callable[..., Any] | None = None
    get_context_stats: Callable[..., Any] | None = None
    get_debug_snapshot: Callable[..., Any] | None = None


def _resolve_buyer_id(storage: Storage, buyer_query: str) -> tuple[str, str]:
    """
    精准定位目标客户（内置防串人护栏）：
    返回 (buyer_id, error_msg)。
    """
    q = (buyer_query or "").strip()
    if not q:
        handoffs = [s for s in storage.list_sessions() if s.get("state") == STATE_HUMAN_HANDOFF]
        if len(handoffs) == 1:
            return str(handoffs[0]["buyer_id"]), ""
        if len(handoffs) >= 2:
            cands = "、".join(
                f"{s.get('remark') or s['buyer_id']}({str(s['buyer_id'])[:8]}…)"
                for s in handoffs[:6]
            )
            return "", f"当前有 {len(handoffs)} 位客户同时处于人工接管状态，为防串人请明确指定客户备注名或ID：{cands}"
        return "", "未指定客户，且当前没有唯一处于人工接管状态的会话。"

    # 精确匹配 buyer_id
    if storage.get_session(q):
        return q, ""

    # 模糊匹配备注/ID
    ql = q.lower()
    sessions = storage.list_sessions()
    exact_remark = [s for s in sessions if (s.get("remark") or "").strip().lower() == ql]
    if len(exact_remark) == 1:
        return str(exact_remark[0]["buyer_id"]), ""
    if len(exact_remark) > 1:
        cands = "、".join(f"{s.get('remark')}({s['buyer_id'][:8]}…)" for s in exact_remark[:5])
        return "", f"匹配到多个同名客户：{cands}，请提供更具体的客户ID。"

    matched = [
        s
        for s in sessions
        if ql in (s.get("remark") or "").lower() or ql in (s.get("buyer_id") or "").lower()
    ]
    if len(matched) == 1:
        return str(matched[0]["buyer_id"]), ""
    if len(matched) > 1:
        cands = "、".join(f"{s.get('remark') or s['buyer_id']}({s['buyer_id'][:8]}…)" for s in matched[:5])
        return "", f"关键词「{q}」匹配到多位客户：{cands}，请明确指定哪一位。"

    return "", f"未找到与「{q}」匹配的客户会话。"


def _staff_id_from_ctx(ctx: BuyerRuntimeContext) -> str:
    bid = str(ctx.buyer_id or "")
    if bid.startswith("staff_ops:"):
        return bid.split(":", 1)[1] or "admin"
    return bid or "admin"


def _coerce(args: Any, schema_cls: type[BaseModel]) -> Any:
    if isinstance(args, schema_cls):
        return args
    if isinstance(args, dict):
        return schema_cls(**args)
    return schema_cls()


# ---- Pydantic Schemas ----

class ListSessionsArgs(BaseModel):
    state_filter: str = Field(default="all", description="筛选状态：all | HUMAN_HANDOFF | WAITING_APPROVAL | AI_ACTIVE")
    limit: int = Field(default=20, ge=1, le=50)


class GetSessionMessagesArgs(BaseModel):
    buyer_query: str = Field(description="客户备注名或 buyer_id")
    limit: int = Field(default=15, ge=1, le=40)


class ReplyToBuyerArgs(BaseModel):
    buyer_query: str = Field(description="客户备注名或 buyer_id（若当前仅有一位人工接管客户可留空）")
    message: str = Field(min_length=1, max_length=2000, description="要原样发送给微信买家的回复内容")
    auto_pause_ai: bool = Field(default=True, description="发送后是否自动保持人工接管防 AI 抢话")


class SetSessionStateArgs(BaseModel):
    buyer_query: str = Field(description="客户备注名或 buyer_id")
    state: str = Field(description="目标状态：AI_ACTIVE（恢复AI托管）或 HUMAN_HANDOFF（暂停AI人工接管）")
    reason: str = Field(default="", max_length=200)
    notify_buyer: bool = Field(default=True)


class UpdateBuyerRemarkArgs(BaseModel):
    buyer_query: str = Field(description="客户备注名或 buyer_id")
    remark: str = Field(default="", max_length=60, description="新的客户备注名")
    note: str = Field(default="", max_length=300, description="客户备忘信息")


class ListApprovalsArgs(BaseModel):
    status: str = Field(default="PENDING", description="PENDING | APPROVED | REJECTED | ESCALATED | ALL")


class DecideApprovalArgs(BaseModel):
    approval_id: int = Field(ge=1, description="审批工单号")
    decision: str = Field(description="APPROVE（同意）| REJECT（拒绝）| ESCALATE（转人工沟通）")
    note: str = Field(default="", max_length=300, description="审批备注或拒绝原因")


class ListBookingsArgs(BaseModel):
    status: str = Field(default="DRAFT", description="DRAFT | CONFIRMED | COMPLETED | CANCELLED | ALL")


class ConfirmBookingArgs(BaseModel):
    booking_id: int = Field(ge=1, description="上门预约单 ID")
    staff_quote: str = Field(default="", max_length=200, description="人工核算报价，例如 ¥1680")
    preferred_time: str = Field(default="", max_length=100, description="确认的上门时间")
    staff_note: str = Field(default="", max_length=300, description="备注信息")
    status: str = Field(default="CONFIRMED", description="CONFIRMED | COMPLETED | CANCELLED")
    notify_buyer: bool = Field(default=True, description="是否立即通知微信买家")


class ListKbArgs(BaseModel):
    keyword: str = Field(default="", max_length=100)


class UpsertKbArgs(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=4000)
    category: str = Field(default="服务说明", max_length=60)
    tags: str = Field(default="", max_length=300, description="逗号分隔的关键词标签")
    doc_id: str = Field(default="", max_length=80, description="已有条目 ID（新增可留空）")


class DeleteKbArgs(BaseModel):
    doc_id: str = Field(min_length=1, max_length=80)


class TestKbSearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    top_k: int = Field(default=3, ge=1, le=8)


class EmptyArgs(BaseModel):
    pass


class InspectDebugArgs(BaseModel):
    buyer_query: str = Field(default="", max_length=80)
    msg_id: int = Field(default=0, ge=0)


class SaveMemoryArgs(BaseModel):
    category: str = Field(default="note", description="preference（老板偏好）| rule（店铺规则）| decision（重要决策）| note（备忘）")
    title: str = Field(min_length=1, max_length=80, description="简短标题")
    content: str = Field(min_length=1, max_length=1000, description="记忆内容")
    importance: int = Field(default=4, ge=1, le=5, description="重要程度 1~5（preference/rule 且 >=4 会每轮置顶注入）")
    tags: str = Field(default="", max_length=200, description="逗号分隔标签")


class SearchMemoryArgs(BaseModel):
    query: str = Field(default="", max_length=200, description="检索词；留空则列出全部最近记忆")
    top_k: int = Field(default=6, ge=1, le=20)


class DeleteMemoryArgs(BaseModel):
    memory_id: int = Field(ge=1)


class CompactContextArgs(BaseModel):
    reason: str = Field(default="管理员主动触发压缩", max_length=120)


def register_staff_workspace_tools(
    registry: ToolRegistry,
    *,
    storage: Storage | None = None,
    rag: LocalKnowledgeRAG | None = None,
    staff_memory: StaffRagMemoryStore | None = None,
    hooks: StaffActionHooks | None = None,
) -> None:
    """注册仅限商家管理员（staff/admin）使用的全能工作台工具。"""
    active_hooks = hooks or StaffActionHooks()

    # 1. 客服会话与代聊域
    if storage is not None:
        async def _list_sessions(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, ListSessionsArgs)
            sessions = storage.list_sessions()
            sf = (args.state_filter or "all").strip().upper()
            if sf and sf != "ALL":
                sessions = [s for s in sessions if str(s.get("state", "")).upper() == sf]
            slim = [
                {
                    "buyer_id": s["buyer_id"],
                    "remark": s.get("remark") or "",
                    "state": s.get("state"),
                    "handoff_reason": s.get("handoff_reason") or "",
                    "unread_count": s.get("unread_count", 0),
                    "last_message": (s.get("last_message") or "")[:100],
                    "updated_at": s.get("updated_at") or "",
                }
                for s in sessions[: args.limit]
            ]
            return json.dumps({"ok": True, "count": len(slim), "sessions": slim}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_list_sessions",
                description="【仅管理员】查询微信小店买家会话列表（可按 HUMAN_HANDOFF / WAITING_APPROVAL / AI_ACTIVE / all 筛选）。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L0_READ_PUBLIC,
                args_schema=ListSessionsArgs,
                handler=_list_sessions,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _get_session_messages(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, GetSessionMessagesArgs)
            bid, err = _resolve_buyer_id(storage, args.buyer_query)
            if err:
                return json.dumps({"ok": False, "errmsg": err}, ensure_ascii=False)
            sess = storage.get_session(bid) or {}
            msgs = storage.list_messages(bid)[-args.limit :]
            slim_msgs = [
                {
                    "id": m.get("id"),
                    "role": m.get("role"),
                    "content": str(m.get("content") or "")[:400],
                    "created_at": m.get("created_at"),
                }
                for m in msgs
            ]
            return json.dumps(
                {
                    "ok": True,
                    "buyer_id": bid,
                    "remark": sess.get("remark") or "",
                    "state": sess.get("state"),
                    "handoff_reason": sess.get("handoff_reason") or "",
                    "messages": slim_msgs,
                },
                ensure_ascii=False,
            )

        registry.register(
            ToolSpec(
                name="staff_get_session_messages",
                description="【仅管理员】读取指定微信客户的最近聊天记录与会话状态（支持按备注名或 buyer_id 查询）。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L0_READ_PUBLIC,
                args_schema=GetSessionMessagesArgs,
                handler=_get_session_messages,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _reply_to_buyer(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, ReplyToBuyerArgs)
            bid, err = _resolve_buyer_id(storage, args.buyer_query)
            if err:
                return json.dumps({"ok": False, "errmsg": err}, ensure_ascii=False)
            if active_hooks.reply_to_buyer is None:
                return json.dumps({"ok": False, "errmsg": "回复执行器未绑定"}, ensure_ascii=False)
            res = await active_hooks.reply_to_buyer(bid, args.message.strip(), auto_pause_ai=args.auto_pause_ai)
            storage.set_setting("feishu_active_buyer_id", bid)
            sess = storage.get_session(bid) or {}
            return json.dumps(
                {
                    "ok": True,
                    "buyer_id": bid,
                    "remark": sess.get("remark") or "",
                    "sent_message": args.message.strip(),
                    "auto_paused_ai": args.auto_pause_ai,
                    "result": res if isinstance(res, dict) else {"status": "ok"},
                },
                ensure_ascii=False,
            )

        registry.register(
            ToolSpec(
                name="staff_reply_to_buyer",
                description="【仅管理员】代老板向指定微信买家发送回复消息（内置防串人校验；对象明确无歧义时直接执行）。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L2_WRITE_AUTO,
                args_schema=ReplyToBuyerArgs,
                handler=_reply_to_buyer,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _set_session_state(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, SetSessionStateArgs)
            bid, err = _resolve_buyer_id(storage, args.buyer_query)
            if err:
                return json.dumps({"ok": False, "errmsg": err}, ensure_ascii=False)
            target = (args.state or "").strip().upper()
            if target not in (STATE_AI_ACTIVE, STATE_HUMAN_HANDOFF):
                return json.dumps({"ok": False, "errmsg": "state 仅支持 AI_ACTIVE 或 HUMAN_HANDOFF"}, ensure_ascii=False)
            if active_hooks.set_session_state is not None:
                await active_hooks.set_session_state(
                    bid,
                    target,
                    args.reason or ("飞书 Boss Agent 切换" if target == STATE_AI_ACTIVE else "飞书 Boss Agent 接管"),
                    notify_buyer=args.notify_buyer,
                )
            else:
                storage.set_session_state(bid, target, args.reason)
            if target == STATE_HUMAN_HANDOFF:
                storage.set_setting("feishu_active_buyer_id", bid)
            elif storage.get_setting("feishu_active_buyer_id") == bid:
                storage.set_setting("feishu_active_buyer_id", "")
            return json.dumps({"ok": True, "buyer_id": bid, "new_state": target}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_set_session_state",
                description="【仅管理员】切换指定微信买家会话状态：恢复 AI 托管（AI_ACTIVE）或手动人工接管暂停 AI（HUMAN_HANDOFF）。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L2_WRITE_AUTO,
                args_schema=SetSessionStateArgs,
                handler=_set_session_state,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _update_remark(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, UpdateBuyerRemarkArgs)
            bid, err = _resolve_buyer_id(storage, args.buyer_query)
            if err:
                return json.dumps({"ok": False, "errmsg": err}, ensure_ascii=False)
            updated = storage.update_session_remark(bid, remark=args.remark.strip(), note=args.note.strip())
            return json.dumps({"ok": True, "buyer_id": bid, "session": updated}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_update_buyer_remark",
                description="【仅管理员】修改指定微信客户的备注名和客户备忘。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L2_WRITE_AUTO,
                args_schema=UpdateBuyerRemarkArgs,
                handler=_update_remark,
                allowed_roles=("staff", "admin"),
            )
        )

        # 2. 高危审批与预约工单域
        async def _list_approvals(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, ListApprovalsArgs)
            st = (args.status or "PENDING").strip().upper()
            items = storage.list_approvals(status=None if st == "ALL" else st)
            return json.dumps({"ok": True, "count": len(items), "approvals": items[:20]}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_list_approvals",
                description="【仅管理员】查询高危退款/售后 HITL 审批队列（默认查 PENDING 待审批）。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L0_READ_PUBLIC,
                args_schema=ListApprovalsArgs,
                handler=_list_approvals,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _decide_approval(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, DecideApprovalArgs)
            dec = (args.decision or "").strip().upper()
            if dec not in ("APPROVE", "REJECT", "ESCALATE"):
                return json.dumps({"ok": False, "errmsg": "decision 仅支持 APPROVE / REJECT / ESCALATE"}, ensure_ascii=False)
            if active_hooks.decide_approval is None:
                return json.dumps({"ok": False, "errmsg": "审批执行器未绑定"}, ensure_ascii=False)
            updated = await active_hooks.decide_approval(args.approval_id, dec, args.note.strip() or f"飞书 Boss Agent {dec}")
            return json.dumps({"ok": True, "approval": updated}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_decide_approval",
                description="【仅管理员】执行审批工单决议（APPROVE 同意退款 / REJECT 拒绝 / ESCALATE 转人工）；单号明确无歧义时直接执行。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L2_WRITE_AUTO,
                args_schema=DecideApprovalArgs,
                handler=_decide_approval,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _list_bookings(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, ListBookingsArgs)
            st = (args.status or "DRAFT").strip().upper()
            items = storage.list_bookings(status=None if st == "ALL" else st, limit=20)
            return json.dumps({"ok": True, "count": len(items), "bookings": items}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_list_bookings",
                description="【仅管理员】查询上门保洁/定制报价预约工单列表（默认查 DRAFT 待确认报价）。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L0_READ_PUBLIC,
                args_schema=ListBookingsArgs,
                handler=_list_bookings,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _confirm_booking(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, ConfirmBookingArgs)
            if active_hooks.confirm_booking is not None:
                res = await active_hooks.confirm_booking(
                    args.booking_id,
                    status=args.status.upper(),
                    staff_quote=args.staff_quote.strip(),
                    preferred_time=args.preferred_time.strip(),
                    staff_note=args.staff_note.strip(),
                    notify_buyer=args.notify_buyer,
                )
                return json.dumps({"ok": True, "booking": res}, ensure_ascii=False)
            updated = storage.update_booking(
                args.booking_id,
                {
                    "status": args.status.upper(),
                    "staff_quote": args.staff_quote.strip(),
                    "preferred_time": args.preferred_time.strip(),
                    "staff_note": args.staff_note.strip(),
                },
            )
            return json.dumps({"ok": bool(updated), "booking": updated}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_confirm_booking",
                description="【仅管理员】确认上门预约报价与排期，并可立即通知微信买家。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L2_WRITE_AUTO,
                args_schema=ConfirmBookingArgs,
                handler=_confirm_booking,
                allowed_roles=("staff", "admin"),
            )
        )

        # 3. 工作台总览与排错快照
        async def _workspace_overview(_args: EmptyArgs, ctx: BuyerRuntimeContext) -> str:
            pending = storage.list_approvals(status="PENDING")
            sessions = storage.list_sessions()
            handoffs = [s for s in sessions if s.get("state") == STATE_HUMAN_HANDOFF]
            drafts = storage.list_bookings(status="DRAFT", limit=10)
            alerts = storage.list_recent_feishu_ops_alerts(limit=3, max_age_hours=24.0)
            usage = storage.get_daily_usage()
            ctx_stats: dict[str, Any] = {}
            if active_hooks.get_context_stats is not None:
                try:
                    ctx_stats = await active_hooks.get_context_stats(staff_id=_staff_id_from_ctx(ctx))
                except Exception:
                    ctx_stats = {}
            return json.dumps(
                {
                    "ok": True,
                    "pending_approvals_count": len(pending),
                    "pending_approvals": [
                        {"id": a["id"], "amount": (a.get("payload") or {}).get("amount"), "summary": a.get("summary", "")[:80]}
                        for a in pending[:5]
                    ],
                    "handoff_sessions_count": len(handoffs),
                    "handoff_sessions": [
                        {"buyer_id": s["buyer_id"], "remark": s.get("remark") or "", "reason": s.get("handoff_reason") or ""}
                        for s in handoffs[:5]
                    ],
                    "draft_bookings_count": len(drafts),
                    "recent_alerts": [{"title": a.get("title"), "created_at": a.get("created_at")} for a in alerts],
                    "daily_usage": usage,
                    "context_stats": ctx_stats,
                },
                ensure_ascii=False,
            )

        registry.register(
            ToolSpec(
                name="staff_get_workspace_overview",
                description="【仅管理员】一键汇总全店实时待办（待审批退款、人工接管会话、待确认预约、近24h告警、今日Token与当前上下文占用率）。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L0_READ_PUBLIC,
                args_schema=EmptyArgs,
                handler=_workspace_overview,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _inspect_debug(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, InspectDebugArgs)
            if active_hooks.get_debug_snapshot is not None:
                bid = ""
                if args.buyer_query:
                    bid, err = _resolve_buyer_id(storage, args.buyer_query)
                    if err:
                        return json.dumps({"ok": False, "errmsg": err}, ensure_ascii=False)
                res = await active_hooks.get_debug_snapshot(buyer_id=bid, msg_id=args.msg_id)
                return json.dumps({"ok": True, "snapshot": res}, ensure_ascii=False)
            return json.dumps({"ok": False, "errmsg": "排错快照服务未绑定"}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_inspect_debug_snapshot",
                description="【仅管理员】按消息号 msg_id 或客户备注查看脱敏后的 AI 执行轨迹、工具调用与排错快照。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L0_READ_PUBLIC,
                args_schema=InspectDebugArgs,
                handler=_inspect_debug,
                allowed_roles=("staff", "admin"),
            )
        )

    # 4. 在线知识库域
    if rag is not None:
        async def _list_kb(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, ListKbArgs)
            docs = rag.load_docs()
            kw = (args.keyword or "").strip().lower()
            if kw:
                docs = [
                    d
                    for d in docs
                    if kw in (d.get("title", "") + d.get("content", "") + " ".join(d.get("tags") or [])).lower()
                ]
            return json.dumps({"ok": True, "rag_mode": rag.mode_name, "count": len(docs), "docs": docs[:25]}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_list_kb",
                description="【仅管理员】查看或关键词搜索在线知识库（FAQ/政策/服务规则）。",
                domain=ToolDomain.STAFF_KB,
                permission=PermissionLevel.L0_READ_PUBLIC,
                args_schema=ListKbArgs,
                handler=_list_kb,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _upsert_kb(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, UpsertKbArgs)
            tags = [x.strip() for x in args.tags.replace("，", ",").split(",") if x.strip()]
            doc = rag.upsert_doc(
                {
                    "id": args.doc_id.strip(),
                    "title": args.title.strip(),
                    "category": args.category.strip() or "服务说明",
                    "tags": tags,
                    "content": args.content.strip(),
                }
            )
            sync = rag.sync_vectors(doc_ids=[doc["id"]])
            return json.dumps({"ok": True, "doc": doc, "vector_sync": sync}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_upsert_kb",
                description="【仅管理员】新增或更新在线知识库条目并自动触发增量向量同步。",
                domain=ToolDomain.STAFF_KB,
                permission=PermissionLevel.L2_WRITE_AUTO,
                args_schema=UpsertKbArgs,
                handler=_upsert_kb,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _delete_kb(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, DeleteKbArgs)
            deleted = rag.delete_doc(args.doc_id.strip())
            return json.dumps({"ok": bool(deleted), "doc_id": args.doc_id.strip(), "deleted": deleted}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_delete_kb",
                description="【仅管理员】删除指定 doc_id 的知识库条目。",
                domain=ToolDomain.STAFF_KB,
                permission=PermissionLevel.L2_WRITE_AUTO,
                args_schema=DeleteKbArgs,
                handler=_delete_kb,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _test_kb(args: Any, _ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, TestKbSearchArgs)
            hits = rag.search(args.query.strip(), top_k=args.top_k)
            return json.dumps({"ok": True, "rag_mode": rag.mode_name, "hits": hits}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_test_kb_search",
                description="【仅管理员】测试买家问题在当前知识库（Hybrid RRF / BM25）下的召回结果与得分。",
                domain=ToolDomain.STAFF_KB,
                permission=PermissionLevel.L0_READ_PUBLIC,
                args_schema=TestKbSearchArgs,
                handler=_test_kb,
                allowed_roles=("staff", "admin"),
            )
        )

    # 5. 老板 RAG 长期记忆与上下文压缩
    if staff_memory is not None:
        async def _save_mem(args: Any, ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, SaveMemoryArgs)
            tags = [x.strip() for x in args.tags.replace("，", ",").split(",") if x.strip()]
            saved = staff_memory.save_memory(
                _staff_id_from_ctx(ctx),
                category=args.category,
                title=args.title,
                content=args.content,
                tags=tags,
                importance=args.importance,
                source="llm_tool",
            )
            if not saved:
                return json.dumps({"ok": False, "errmsg": "记忆保存失败（内容可能为空或包含敏感密钥）"}, ensure_ascii=False)
            return json.dumps({"ok": True, "memory": saved}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_save_memory",
                description="【仅管理员】将老板明确交代的长期偏好、运营规则、默认参数或重要决策存入 RAG 长期记忆库。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L2_WRITE_AUTO,
                args_schema=SaveMemoryArgs,
                handler=_save_mem,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _search_mem(args: Any, ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, SearchMemoryArgs)
            sid = _staff_id_from_ctx(ctx)
            items = (
                staff_memory.search(sid, args.query.strip(), top_k=args.top_k)
                if args.query.strip()
                else staff_memory.list_all(sid, limit=args.top_k)
            )
            return json.dumps({"ok": True, "count": len(items), "memories": items}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_search_memory",
                description="【仅管理员】用 Hybrid RAG 检索老板历史偏好、运营规则与过往重要决策（query 留空可列出最近全部记忆）。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L0_READ_PUBLIC,
                args_schema=SearchMemoryArgs,
                handler=_search_mem,
                allowed_roles=("staff", "admin"),
            )
        )

        async def _delete_mem(args: Any, ctx: BuyerRuntimeContext) -> str:
            args = _coerce(args, DeleteMemoryArgs)
            ok = staff_memory.delete_memory(_staff_id_from_ctx(ctx), args.memory_id)
            return json.dumps({"ok": ok, "memory_id": args.memory_id}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name="staff_delete_memory",
                description="【仅管理员】删除指定 ID 的老板长期记忆。",
                domain=ToolDomain.STAFF_CS,
                permission=PermissionLevel.L2_WRITE_AUTO,
                args_schema=DeleteMemoryArgs,
                handler=_delete_mem,
                allowed_roles=("staff", "admin"),
            )
        )

    async def _compact_ctx(args: Any, ctx: BuyerRuntimeContext) -> str:
        args = _coerce(args, CompactContextArgs)
        if active_hooks.compact_context is None:
            return json.dumps({"ok": False, "errmsg": "上下文压缩器未绑定"}, ensure_ascii=False)
        res = await active_hooks.compact_context(staff_id=_staff_id_from_ctx(ctx), reason=args.reason)
        return json.dumps({"ok": True, **res}, ensure_ascii=False)

    registry.register(
        ToolSpec(
            name="staff_compact_context",
            description="【仅管理员】立即压缩当前会话的早期上下文并提炼长期事实存入 RAG 记忆库，汇报压缩前后 Token 占用率。",
            domain=ToolDomain.STAFF_CS,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=CompactContextArgs,
            handler=_compact_ctx,
            allowed_roles=("staff", "admin"),
        )
    )
