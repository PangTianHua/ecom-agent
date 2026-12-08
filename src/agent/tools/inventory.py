from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.channels.base import ChannelAdapter


class LowStockCheckArgs(BaseModel):
    threshold: int = Field(default=5, ge=0, le=1000, description="低库存预警阈值")


class AdjustStockExtensionArgs(BaseModel):
    product_id: str = Field(description="商品 ID")
    sku_id: str = Field(default="", description="SKU ID")
    delta: int = Field(description="库存增减量（正数补货，负数扣减）")
    reason: str = Field(default="商家库存调整", description="变更原因")


def register_inventory_tools(registry: ToolRegistry, adapter: ChannelAdapter) -> None:
    """
    库存管理域扩展槽位（仅对 staff / admin 角色授权，对 buyer 角色完全不可见且禁止调用）。
    未来开通运营助手 / 商家后台 Agent 时可直接启用并融入统一 StateGraph。
    """

    async def handle_low_stock_check(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        threshold = int(args.get("threshold", 5) or 5)
        products = await adapter.list_products()
        alerts: list[dict[str, Any]] = []
        for p in products:
            pid = str(p.get("product_id", ""))
            detail = await adapter.get_product_stock(pid)
            stock_info = detail.get("stock")
            if isinstance(stock_info, dict):
                low_skus = {k: v for k, v in stock_info.items() if isinstance(v, (int, float)) and v <= threshold}
                if low_skus:
                    alerts.append({"product_id": pid, "name": detail.get("name", pid), "low_skus": low_skus})
        return {"threshold": threshold, "alert_count": len(alerts), "alerts": alerts}

    async def handle_adjust_stock_stub(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return {"status": "extension_not_enabled", "message": "库存写接口为预留扩展位，接入微信小店 stock/update 后启用"}

    registry.register(
        ToolSpec(
            name="check_low_stock_alerts",
            description="[商家管理扩展位] 巡检店铺低库存商品与缺货 SKU（仅限 staff/admin 角色）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=LowStockCheckArgs,
            handler=handle_low_stock_check,
            allowed_roles=("staff", "admin"),
            enabled=True,
            extension_slot=True,
            tags=("inventory", "staff_only", "extension"),
        )
    )

    registry.register(
        ToolSpec(
            name="adjust_sku_stock",
            description="[商家管理扩展位] 调整指定 SKU 库存（高危写操作，仅限 staff/admin 且强制 HITL 审批）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L3_WRITE_HITL,
            args_schema=AdjustStockExtensionArgs,
            handler=handle_adjust_stock_stub,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=False,
            extension_slot=True,
            tags=("inventory", "write", "staff_only", "extension"),
        )
    )
