from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.channels.base import ChannelAdapter


class EmptyArgs(BaseModel):
    pass


class GetOrderArgs(BaseModel):
    order_id: str = Field(
        default="",
        description="订单号（系统会自动按当前买家身份强隔离校验归属，禁止查询他人订单）",
    )


class AddressChangeExtensionArgs(BaseModel):
    order_id: str = Field(description="待修改收货地址的未发货订单号")
    new_address_summary: str = Field(description="买家期望修改的新收货信息摘要")


class ExpressInterceptExtensionArgs(BaseModel):
    order_id: str = Field(description="待申请快递拦截的订单号")
    reason: str = Field(default="买家申请拦截", description="拦截原因")


def register_order_tools(registry: ToolRegistry, adapter: ChannelAdapter) -> None:
    async def handle_list_orders(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        # 身份强隔离：强制使用不可伪造的 ctx.buyer_id
        return await adapter.list_orders(ctx.buyer_id)

    async def handle_get_order(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        order_id = str(args.get("order_id") or "").strip()
        if not order_id and ctx.incoming_card and ctx.incoming_card.order_id:
            order_id = ctx.incoming_card.order_id
        if not order_id:
            return {"error": "缺少 order_id，请让买家提供订单号或直接调用 list_orders 查看本人近期订单"}
        order = await adapter.get_order(ctx.buyer_id, order_id)
        if not order:
            return {
                "found": False,
                "order_id": order_id,
                "message": "未查到当前买家账号下的该笔订单（可能单号有误，或该订单属于其他微信账号，出于隐私安全无法查询他人订单）。",
            }
        return order

    # -------- 预留扩展位：售中改地址 / 快递拦截（未来接入微信小店对应写接口后将 enabled=True 即可自动并入统一 StateGraph HITL 流程） --------
    async def handle_address_change_stub(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return {"status": "extension_not_enabled", "message": "修改收货地址接口暂未启用，请转人工处理"}

    async def handle_express_intercept_stub(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return {"status": "extension_not_enabled", "message": "快递拦截接口暂未启用，请转人工处理"}

    registry.register(
        ToolSpec(
            name="list_orders",
            description="查询当前对话买家自己的近期订单列表与物流状态（身份自动隔离，仅限本人订单）。",
            domain=ToolDomain.ORDERS,
            permission=PermissionLevel.L1_READ_SCOPED,
            args_schema=EmptyArgs,
            handler=handle_list_orders,
            tags=("orders", "read", "scoped"),
        )
    )

    registry.register(
        ToolSpec(
            name="get_order",
            description="按订单号查询当前买家名下某笔订单的详细信息与支付/物流状态。收到订单卡片时请优先调用。",
            domain=ToolDomain.ORDERS,
            permission=PermissionLevel.L1_READ_SCOPED,
            args_schema=GetOrderArgs,
            handler=handle_get_order,
            tags=("orders", "read", "scoped", "card"),
        )
    )

    registry.register(
        ToolSpec(
            name="request_address_change",
            description="[扩展位] 为未发货订单提交修改收货地址申请（高危写操作，自动接入 HITL 审批）。",
            domain=ToolDomain.ORDERS,
            permission=PermissionLevel.L3_WRITE_HITL,
            args_schema=AddressChangeExtensionArgs,
            handler=handle_address_change_stub,
            idempotent=True,
            enabled=False,
            extension_slot=True,
            tags=("orders", "write", "extension"),
        )
    )

    registry.register(
        ToolSpec(
            name="request_express_intercept",
            description="[扩展位] 为已发货订单提交快递拦截工单（高危写操作，自动接入 HITL 审批）。",
            domain=ToolDomain.ORDERS,
            permission=PermissionLevel.L3_WRITE_HITL,
            args_schema=ExpressInterceptExtensionArgs,
            handler=handle_express_intercept_stub,
            idempotent=True,
            enabled=False,
            extension_slot=True,
            tags=("orders", "write", "extension"),
        )
    )
