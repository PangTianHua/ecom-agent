from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from src.agent.bi_brain import build_daily_ops_brief, diagnose_store_health
from src.agent.bi_sql import BiSqlSandboxError, ReadOnlyBiSqlSandbox
from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.channels.base import ChannelAdapter

if TYPE_CHECKING:
    from src.storage import Storage


class StaffBiBriefArgs(BaseModel):
    ds: str = Field(default="", description="罗盘统计日期 YYYYMMDD（留空默认昨天 T+1）")
    days: int = Field(default=7, ge=1, le=30, description="本地客服统计窗口天数（默认 7）")


class StaffCompassArgs(BaseModel):
    ds: str = Field(default="", description="统计日期 YYYYMMDD（留空默认昨天 T+1）")
    product_id: str = Field(default="", description="可选：指定单品 product_id；留空返回店铺概览+热销榜")
    limit: int = Field(default=10, ge=1, le=50, description="榜单数量")


class StaffFundsArgs(BaseModel):
    days: int = Field(default=7, ge=1, le=90, description="资金流水回溯天数（默认 7）")


class StaffDiagnosisArgs(BaseModel):
    ds: str = Field(default="", description="罗盘日期 YYYYMMDD（留空默认昨天 T+1）")


class StaffBiSqlArgs(BaseModel):
    sql: str = Field(
        description="只读 SELECT/WITH SQL 查询（仅限表：sessions, messages, approvals, events, daily_usage, service_bookings, sku_costs）"
    )


def register_bi_ops_tools(
    registry: ToolRegistry,
    adapter: ChannelAdapter,
    *,
    storage: Storage | None = None,
) -> None:
    """v1.0.0 商家 BI 经营大脑与只读 SQL 分析工具（严格 staff/admin 专属）"""

    async def handle_daily_brief(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        if storage is None:
            return {"ok": False, "errmsg": "未挂载 Storage，无法生成经营简报"}
        return await build_daily_ops_brief(
            storage,
            adapter,
            ds=str(args.get("ds") or ""),
            days=int(args.get("days", 7) or 7),
        )

    async def handle_compass(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        ds = str(args.get("ds") or "")
        pid = str(args.get("product_id") or "").strip()
        if pid:
            return await adapter.get_compass_product_data(pid, ds=ds)
        overall = await adapter.get_compass_shop_overall(ds=ds)
        plist = await adapter.get_compass_product_list(ds=ds, limit=int(args.get("limit", 10) or 10))
        return {"ok": True, "overall": overall, "product_list": plist}

    async def handle_funds(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        bal = await adapter.get_funds_balance()
        flows = await adapter.get_funds_flow_list(days=int(args.get("days", 7) or 7), page_size=10)
        return {"ok": True, "balance": bal, "flows": flows}

    async def handle_diagnosis(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        if storage is None:
            return {"ok": False, "errmsg": "未挂载 Storage，无法执行店铺诊断"}
        return await diagnose_store_health(storage, adapter, ds=str(args.get("ds") or ""))

    async def handle_bi_sql(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        if storage is None:
            return {"ok": False, "errmsg": "未挂载 Storage，无法执行只读 SQL"}
        try:
            return ReadOnlyBiSqlSandbox.execute(storage.db_path, str(args.get("sql") or ""))
        except BiSqlSandboxError as exc:
            return {"ok": False, "errmsg": str(exc)}

    tools = [
        ToolSpec("staff_get_daily_ops_brief", "[商家专属] 生成店铺每日经营简报（融合罗盘GMV/转化、资金余额、待发货/低库存与AI客服解决率）。", ToolDomain.INVENTORY, PermissionLevel.L0_READ_PUBLIC, StaffBiBriefArgs, handle_daily_brief, ("staff", "admin"), timeout_s=25.0, tags=("inventory", "staff_only", "merchant_ops")),
        ToolSpec("staff_get_compass_metrics", "[商家专属] 查询微信小店电商罗盘 T+1 店铺整体或单品流量/成交/退款数据。", ToolDomain.INVENTORY, PermissionLevel.L0_READ_PUBLIC, StaffCompassArgs, handle_compass, ("staff", "admin"), timeout_s=20.0, tags=("inventory", "staff_only", "merchant_ops")),
        ToolSpec("staff_get_funds_summary", "[商家专属] 查询微信小店可提现余额、待结算金额与近期资金流水。", ToolDomain.INVENTORY, PermissionLevel.L0_READ_PUBLIC, StaffFundsArgs, handle_funds, ("staff", "admin"), timeout_s=20.0, tags=("inventory", "staff_only", "merchant_ops")),
        ToolSpec("staff_diagnose_store_health", "[商家专属] 对在售商品执行只读健康诊断（高退款/低转化/毛利风险/低库存），输出可执行优化建议。", ToolDomain.INVENTORY, PermissionLevel.L0_READ_PUBLIC, StaffDiagnosisArgs, handle_diagnosis, ("staff", "admin"), timeout_s=25.0, tags=("inventory", "staff_only", "merchant_ops")),
        ToolSpec("staff_query_bi_sql", "[商家专属] 在只读安全沙箱内执行 SELECT/WITH SQL 统计本地客服会话、审批、成本与预约数据。", ToolDomain.INVENTORY, PermissionLevel.L0_READ_PUBLIC, StaffBiSqlArgs, handle_bi_sql, ("staff", "admin"), timeout_s=10.0, max_arg_str_len=1500, tags=("inventory", "staff_only", "merchant_ops")),
    ]
    for spec in tools:
        registry.register(spec)
