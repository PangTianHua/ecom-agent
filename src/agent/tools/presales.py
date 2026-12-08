from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.sandbox import SafeMathSandbox, SafeMathSandboxError
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.channels.base import ChannelAdapter


class EmptyArgs(BaseModel):
    pass


class GetProductStockArgs(BaseModel):
    product_id: str = Field(
        default="",
        description="商品 ID，可从买家发送的商品卡片或 list_products 获取",
    )


class CalculateOrderAmountArgs(BaseModel):
    expression: str = Field(
        description="纯数学算术表达式，仅支持数字、+ - * / // %、括号以及 round/min/max/abs，例如 '199 * 2 + 60 - 20'",
    )
    description: str = Field(
        default="",
        description="本次金额核算说明（例如：2份开荒保洁加擦玻璃减20元优惠）",
    )


def register_presales_tools(registry: ToolRegistry, adapter: ChannelAdapter) -> None:
    async def handle_list_products(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return await adapter.list_products()

    async def handle_get_product_stock(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        if not pid and ctx.incoming_card and ctx.incoming_card.product_id:
            pid = ctx.incoming_card.product_id
        if not pid:
            products = await adapter.list_products()
            if not products:
                return {"error": "当前店铺暂无在售商品"}
            pid = str(products[0].get("product_id", ""))
        return await adapter.get_product_stock(pid)

    async def handle_calculate_order_amount(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        expr = str(args.get("expression") or "").strip()
        desc = str(args.get("description") or "").strip()
        try:
            amount = SafeMathSandbox.evaluate(expr)
            return {
                "expression": expr,
                "description": desc,
                "amount_yuan": amount,
                "formatted": f"¥{amount:.2f}",
                "sandbox": "SafeMathSandbox(AST)",
            }
        except SafeMathSandboxError as exc:
            return {"error": f"算术沙箱拒绝执行：{exc}", "expression": expr}

    registry.register(
        ToolSpec(
            name="list_products",
            description="获取当前微信小店在售商品列表，返回结果已包含商品ID、标题、实时售价与各规格实时库存（信息已完整时无需再重复调用 get_product_stock）。",
            domain=ToolDomain.PRESALES,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=EmptyArgs,
            handler=handle_list_products,
            tags=("presales", "read"),
        )
    )

    registry.register(
        ToolSpec(
            name="get_product_stock",
            description="查询指定商品 ID 的最新实时库存、SKU 规格、价格和详细属性。收到商品卡片时请优先调用。",
            domain=ToolDomain.PRESALES,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=GetProductStockArgs,
            handler=handle_get_product_stock,
            tags=("presales", "read", "card"),
        )
    )

    registry.register(
        ToolSpec(
            name="calculate_order_amount",
            description="在安全 AST 算术沙箱中精确计算多件商品总价、面积加价、满减优惠或部分退款金额，严禁自行心算。",
            domain=ToolDomain.PRESALES,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=CalculateOrderAmountArgs,
            handler=handle_calculate_order_amount,
            tags=("presales", "aftersale", "calc", "math_sandbox"),
        )
    )
