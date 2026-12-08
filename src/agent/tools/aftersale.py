from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.channels.base import ChannelAdapter


class EmptyArgs(BaseModel):
    pass


class RequestRefundApprovalArgs(BaseModel):
    aftersale_order_id: str = Field(
        default="",
        description="待处理的售后单号（可留空自动匹配当前买家最近一笔待审核售后单）",
    )
    reason: str = Field(default="", description="买家申请退款原因简述")


class ReshipExtensionArgs(BaseModel):
    aftersale_order_id: str = Field(description="待补发/换货的售后单号")
    reason: str = Field(default="商家补发", description="补发原因")


# 已完结/不可重复审批的售后状态关键词
_PROCESSED_AFTERSALE_MARKERS = ("已同意", "已拒绝", "已取消", "已完成", "退款成功", "关闭", "APPROVED", "REJECTED", "CLOSED")


def register_aftersale_tools(
    registry: ToolRegistry,
    adapter: ChannelAdapter,
    *,
    auto_refund_limit: float = 100.0,
) -> None:
    # 针对解析后的真实 aftersale_order_id 加锁（防止 LLM 传空单号 "" 绕过外层幂等锁导致重复自动退款）
    _processed_as_locks: dict[str, float] = {}

    async def handle_list_aftersales(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return await adapter.list_aftersales(ctx.buyer_id)

    async def handle_request_refund_approval(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        """
        动态风控评估器：
        1. 强制查当前买家本人售后单（防模型编造单号或金额）；
        2. 强校验售后单状态仍为待审核（防止已同意/已拒绝单被重复触发退款）；
        3. 解析出真实 aftersale_order_id 后执行二次幂等锁（彻底封堵空单号 "" 绕过）；
        4. 0 < amount <= auto_refund_limit -> 走 L2 低危自动执行；
        5. amount > auto_refund_limit 或金额未知 -> 返回 _requires_hitl 标记，交由统一图 hitl_approval_node 触发原生 interrupt()！
        """
        aftersales = await adapter.list_aftersales(ctx.buyer_id)
        if not aftersales:
            return {
                "status": "no_aftersale_found",
                "message": "当前账号下未查到待处理的售后申请单，请引导买家先在订单详情页点击「申请售后」提交申请。",
            }

        req_id = str(args.get("aftersale_order_id") or "").strip()
        target: dict[str, Any] | None = None
        for item in aftersales:
            if isinstance(item, dict) and (not req_id or str(item.get("aftersale_order_id")) == req_id):
                target = item
                break
        if target is None:
            first = aftersales[0]
            target = first if isinstance(first, dict) else {"aftersale_order_id": str(first), "amount": 999.0}

        as_id = str(target.get("aftersale_order_id", "UNKNOWN"))
        order_id = str(target.get("order_id", ""))
        amount = float(target.get("amount", 0) or 0)
        current_status = str(target.get("status", "") or "")
        reason = str(args.get("reason") or target.get("reason") or "买家申请退款")

        # 业务状态机硬校验：已处理完结的售后单严禁再次触发退款或审批
        if any(m in current_status for m in _PROCESSED_AFTERSALE_MARKERS):
            return {
                "status": "already_processed",
                "aftersale_order_id": as_id,
                "current_status": current_status,
                "message": f"售后单 {as_id} 当前状态为「{current_status}」，已处理完毕，无需重复提交或再次同意退款。",
            }

        if amount > auto_refund_limit or amount <= 0:
            buyer_label = f"{ctx.session_remark}({ctx.buyer_id})" if ctx.session_remark else ctx.buyer_id
            return {
                "_requires_hitl": True,
                "action_type": "accept_aftersale",
                "summary": f"买家 {buyer_label} 申请通过售后单 {as_id}（¥{amount:.2f}，{reason}）",
                "payload": {
                    "aftersale_order_id": as_id,
                    "order_id": order_id,
                    "amount": amount,
                    "reason": reason,
                    "limit": auto_refund_limit,
                },
            }

        # 解析出真实 as_id 后的强幂等锁（防空单号 "" 重放导致二次扣款）
        now = time.time()
        lock_key = f"{ctx.buyer_id}:{as_id}"
        if lock_key in _processed_as_locks and now - _processed_as_locks[lock_key] < 300.0:
            return {
                "status": "already_processed",
                "aftersale_order_id": as_id,
                "message": f"售后单 {as_id} 刚刚已自动审核通过，触发幂等保护无需重复操作。",
            }
        _processed_as_locks[lock_key] = now

        # L2 低危自动执行分支（小额退款直接安全执行，减少人工噪音）
        api_res = await adapter.accept_aftersale(as_id)
        return {
            "status": "auto_approved",
            "aftersale_order_id": as_id,
            "order_id": order_id,
            "amount": amount,
            "limit": auto_refund_limit,
            "api_res": api_res,
        }

    async def handle_reship_stub(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return {"status": "extension_not_enabled", "message": "补发/换货执行接口暂未启用，请转人工处理"}

    registry.register(
        ToolSpec(
            name="list_aftersales",
            description="查询当前买家名下的售后/退款申请单列表（身份自动隔离）。",
            domain=ToolDomain.AFTERSALE,
            permission=PermissionLevel.L1_READ_SCOPED,
            args_schema=EmptyArgs,
            handler=handle_list_aftersales,
            tags=("aftersale", "read", "scoped"),
        )
    )

    registry.register(
        ToolSpec(
            name="request_refund_approval",
            description="当买家明确要求通过某笔售后退款申请时调用。后端自动核验真实金额与状态：小额按规则放行，超过风控上限自动挂起人工审批（HITL）。",
            domain=ToolDomain.AFTERSALE,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=RequestRefundApprovalArgs,
            handler=handle_request_refund_approval,
            idempotent=True,
            tags=("aftersale", "write", "hitl"),
        )
    )

    registry.register(
        ToolSpec(
            name="request_merchant_reship",
            description="[扩展位] 提交商家补发/换货申请（高危写操作，自动接入 HITL 审批）。",
            domain=ToolDomain.AFTERSALE,
            permission=PermissionLevel.L3_WRITE_HITL,
            args_schema=ReshipExtensionArgs,
            handler=handle_reship_stub,
            idempotent=True,
            enabled=False,
            extension_slot=True,
            tags=("aftersale", "write", "extension"),
        )
    )
