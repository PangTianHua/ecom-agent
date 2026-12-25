from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from src.agent.margin_guard import MarginGuardrail
from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.channels.base import ChannelAdapter

if TYPE_CHECKING:
    from src.storage import Storage


class StaffSetCostArgs(BaseModel):
    product_id: str = Field(description="商品 product_id")
    cost_yuan: float = Field(ge=0.0, le=1000000.0, description="单位成本价（元）")
    sku_id: str = Field(default="", description="可选：指定 SKU ID；留空表示整品通用成本")
    min_margin_pct: float = Field(default=15.0, ge=0.0, lt=99.0, description="最低毛利率底线（百分比，默认 15.0）")
    note: str = Field(default="", description="可选备注")


class StaffListCostsArgs(BaseModel):
    product_id: str = Field(default="", description="可选：按 product_id 筛选")


class StaffCreateCouponArgs(BaseModel):
    name: str = Field(min_length=1, max_length=10, description="优惠券名称（最多 10 字）")
    coupon_type: Literal[
        "shop_full_reduce",
        "shop_direct",
        "shop_discount",
        "product_full_reduce",
        "product_direct",
        "product_discount",
    ] = Field(default="shop_full_reduce", description="券类型：店铺满减/直减/折扣 或 商品满减/直减/折扣")
    discount_fee_yuan: float = Field(default=0.0, ge=0.0, le=200.0, description="减免金额（元，满减/直减券必填，上限 200 元）")
    discount_rate: float = Field(default=0.9, ge=0.2, le=1.0, description="折扣比例（如 0.85 表示 8.5 折，折扣券必填）")
    threshold_yuan: float = Field(default=0.0, ge=0.0, description="满减门槛金额（元，满减券必填）")
    product_ids: list[str] = Field(default_factory=list, description="商品券必填：适用的 product_id 列表")
    total_num: int = Field(default=100, ge=1, le=1000000, description="发放总量")
    limit_per_person: int = Field(default=1, ge=1, le=100, description="每人限领张数")
    valid_days: int = Field(default=7, ge=1, le=365, description="领券后有效天数（默认 7 天）")
    receive_days: int = Field(default=14, ge=1, le=365, description="可领取持续天数（默认 14 天）")
    auto_publish: bool = Field(default=True, description="创建后是否立即生效上架（默认 true）")


class StaffListCouponsArgs(BaseModel):
    status: int = Field(default=2, description="券状态：1=编辑中 | 2=已生效(默认) | 3=已过期 | 4=已作废")
    page_size: int = Field(default=20, ge=1, le=50, description="返回数量")


class StaffUpdateCouponStatusArgs(BaseModel):
    coupon_id: str = Field(description="目标优惠券 coupon_id")
    action: Literal["publish", "invalid", "delete"] = Field(description="操作：publish=生效 | invalid=作废 | delete=删除")


class StaffCreateFlashSaleArgs(BaseModel):
    product_id: str = Field(description="商品 product_id")
    title: str = Field(default="限时抢购", max_length=50, description="活动标题（最多 50 字）")
    skus_json: str = Field(
        description='限时抢购 SKU 配置 JSON 数组，例：[{"sku_id":"123","sale_price_yuan":29.9,"sale_stock":20}]',
    )
    duration_hours: float = Field(default=24.0, gt=0.0, le=168.0, description="活动持续小时数（最长 168 小时=7 天）")
    start_delay_minutes: int = Field(default=2, ge=0, le=10080, description="几分钟后开始（默认 2 分钟后）")
    limit_purchase_num: int = Field(default=0, ge=0, le=1000, description="每人限购件数（0 表示不限购）")


class StaffListFlashSalesArgs(BaseModel):
    status: int | None = Field(default=None, description="可选状态：0=未开始 | 1=进行中 | 2=已结束；留空查全部")
    page_size: int = Field(default=20, ge=1, le=50)


class StaffStopFlashSaleArgs(BaseModel):
    task_id: str = Field(description="限时抢购任务 task_id")


class StaffPendingOrdersArgs(BaseModel):
    status: int = Field(default=20, description="订单状态：20=待发货(默认) | 21=部分发货 | 30=待收货 | 10=待付款")
    days: int = Field(default=7, ge=1, le=7, description="回溯天数（1~7 天，默认 7）")


class StaffShipOrderArgs(BaseModel):
    order_id: str = Field(description="订单号 order_id")
    deliver_type: int = Field(default=1, description="发货方式：1=快递发货(默认) | 3=虚拟/服务免物流发货")
    courier: str = Field(default="", description="快递公司名称或编码（如 顺丰 / SF / 中通 / 圆通；deliver_type=1 时建议填写）")
    waybill_id: str = Field(default="", description="快递单号（deliver_type=1 时必填）")


class StaffOrderNoteArgs(BaseModel):
    order_id: str = Field(description="订单号 order_id")
    merchant_notes: str = Field(min_length=1, max_length=500, description="商家内部备注内容")
    tag_color: int | None = Field(default=None, ge=0, le=4, description="可选标旗颜色：0=灰 1=红 2=橙 3=绿 4=蓝")


class StaffOpsPatrolArgs(BaseModel):
    notify: bool = Field(default=False, description="是否顺便推送飞书预警卡片（默认 false 仅返回巡检报告）")


class StaffPatrolMuteArgs(BaseModel):
    action: Literal["mute", "unmute", "list"] = Field(description="操作类型：mute(忽略该商品预警) | unmute(恢复预警) | list(查看已静音列表)")
    product_id: str = Field(default="", description="目标商品 product_id（mute/unmute 时必填）")
    reason: str = Field(default="管理员飞书指令静音", description="静音原因说明")


class StaffAlertPolicyArgs(BaseModel):
    action: Literal["get", "update", "reset"] = Field(default="get", description="操作类型：get(查看当前策略) | update(修改策略) | reset(恢复默认策略)")
    patrol_notify_enabled: bool | None = Field(default=None, description="是否允许后台定时巡检主动推送飞书预警卡片")
    patrol_cooldown_hours: float | None = Field(default=None, ge=1.0, le=168.0, description="巡检告警冷却小时数（1.0~168.0）")
    urgent_only: bool | None = Field(default=None, description="是否仅推送紧急履约预警（超时未发货订单），忽略普通低库存与审核失败")
    daily_brief_enabled: bool | None = Field(default=None, description="是否自动推送每日经营早报")
    quiet_hours_start: str | None = Field(default=None, description="免打扰开始时间 HH:MM（如 22:00；传空串可清空）")
    quiet_hours_end: str | None = Field(default=None, description="免打扰结束时间 HH:MM（如 09:00；传空串可清空）")


def register_merchant_ops_tools(
    registry: ToolRegistry,
    adapter: ChannelAdapter,
    *,
    storage: Storage | None = None,
    margin_guard: MarginGuardrail | None = None,
    ops_scheduler: Any = None,
) -> None:
    """v0.9.0 商家毛利护栏、营销促销（券/秒杀）与订单履约巡检工具（严格 staff/admin 专属）"""

    async def handle_set_cost(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        if storage is None:
            return {"ok": False, "errmsg": "未挂载 Storage，无法保存成本价"}
        rec = storage.upsert_sku_cost(
            product_id=str(args.get("product_id") or ""),
            cost_yuan=float(args.get("cost_yuan", 0.0)),
            sku_id=str(args.get("sku_id") or ""),
            min_margin_pct=float(args.get("min_margin_pct", 15.0)),
            note=str(args.get("note") or ""),
        )
        return {"ok": True, "cost_record": rec}

    async def handle_list_costs(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        if storage is None:
            return {"ok": True, "count": 0, "costs": []}
        items = storage.list_sku_costs(str(args.get("product_id") or ""))
        return {"ok": True, "count": len(items), "costs": items}

    async def handle_create_coupon(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        ctype_map = {
            "product_discount": 3,
            "product_full_reduce": 2,
            "product_direct": 4,
            "shop_discount": 103,
            "shop_full_reduce": 102,
            "shop_direct": 104,
        }
        ckey = str(args.get("coupon_type") or "shop_full_reduce")
        ctype = ctype_map[ckey]
        fee_yuan = float(args.get("discount_fee_yuan", 0.0) or 0.0)
        rate = float(args.get("discount_rate", 0.9) or 0.9)
        thresh_yuan = float(args.get("threshold_yuan", 0.0) or 0.0)
        pids = [str(p).strip() for p in (args.get("product_ids") or []) if str(p).strip()]

        if ctype in (2, 3, 4) and not pids:
            return {"ok": False, "errmsg": "商品券必须提供至少 1 个 product_ids"}

        # 毛利底线硬校验
        if margin_guard is not None:
            price_map: dict[str, float] = {}
            target_pids = pids
            if not target_pids:
                prods = await adapter.list_products(status=5, page_size=30)
                target_pids = [str(p.get("product_id") or "") for p in prods if p.get("product_id")]
                price_map = {str(p["product_id"]): float(p.get("price_yuan", p.get("price", 0.0)) or 0.0) for p in prods if p.get("product_id")}
            else:
                for pid in target_pids:
                    det = await adapter.get_product_detail(pid, data_type=1)
                    if det:
                        price_map[pid] = float(det.get("price_yuan", det.get("price", 0.0)) or 0.0)
            mres = margin_guard.check_coupon_discount(
                price_map,
                coupon_type=ctype,
                discount_fee_yuan=fee_yuan,
                discount_rate=rate,
                threshold_yuan=thresh_yuan,
            )
            if mres.get("blocked"):
                return {"ok": False, "margin_blocked": True, **mres}

        now_ts = int(time.time())
        recv_start = now_ts + 60
        recv_end = recv_start + int(args.get("receive_days", 14) or 14) * 86400
        discount_info: dict[str, Any] = {}
        cond: dict[str, Any] = {}
        if ctype in (2, 3, 4):
            cond["product_ids"] = pids
        if ctype in (2, 102):
            cond["product_price"] = int(round(thresh_yuan * 100))
        if cond:
            discount_info["discount_condition"] = cond
        if ctype in (3, 103):
            discount_info["discount_num"] = int(round(rate * 10000 / 100.0)) * 100
        else:
            discount_info["discount_fee"] = int(round(fee_yuan * 100))

        payload = {
            "type": ctype,
            "name": str(args.get("name") or "").strip()[:10],
            "promote_info": {"promote_type": 1},
            "discount_info": discount_info,
            "receive_info": {
                "start_time": recv_start,
                "end_time": recv_end,
                "limit_num_one_person": int(args.get("limit_per_person", 1) or 1),
                "total_num": int(args.get("total_num", 100) or 100),
            },
            "valid_info": {
                "valid_type": 2,
                "valid_day_num": int(args.get("valid_days", 7) or 7),
            },
            "auto_valid_info": {"auto_valid_type": 1},
        }
        res = await adapter.create_coupon(payload)
        if res.get("ok") and bool(args.get("auto_publish", True)) and res.get("coupon_id"):
            pub = await adapter.update_coupon_status(res["coupon_id"], 2)
            res["published"] = bool(pub.get("ok"))
        return res

    async def handle_list_coupons(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return await adapter.list_coupons(
            status=int(args.get("status", 2) or 2),
            page_size=int(args.get("page_size", 20) or 20),
        )

    async def handle_update_coupon_status(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        amap = {"publish": 2, "invalid": 4, "delete": 5}
        st = amap[str(args.get("action") or "invalid")]
        return await adapter.update_coupon_status(str(args.get("coupon_id") or ""), st)

    async def handle_create_flash_sale(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        try:
            skus_in = json.loads(str(args.get("skus_json") or "[]"))
        except Exception as exc:
            return {"ok": False, "errmsg": f"skus_json 不是合法 JSON：{exc}"}
        if not isinstance(skus_in, list) or not skus_in:
            return {"ok": False, "errmsg": "skus_json 必须是非空 JSON 数组"}

        if margin_guard is not None:
            mres = margin_guard.check_skus_patch(pid, skus_in)
            if mres.get("blocked"):
                return {"ok": False, "margin_blocked": True, **mres}

        now_ts = int(time.time())
        start_ts = now_ts + max(1, int(args.get("start_delay_minutes", 2) or 2)) * 60
        end_ts = start_ts + int(float(args.get("duration_hours", 24.0) or 24.0) * 3600)
        sku_items = []
        for s in skus_in:
            if not isinstance(s, dict) or not s.get("sku_id"):
                continue
            p_cents = (
                int(round(float(s["sale_price_yuan"]) * 100))
                if s.get("sale_price_yuan") is not None
                else int(s.get("sale_price") or 0)
            )
            sku_items.append(
                {
                    "sku_id": str(s["sku_id"]),
                    "sale_price": p_cents,
                    "sale_stock": int(s.get("sale_stock", s.get("stock_num", 10))),
                }
            )
        if not sku_items:
            return {"ok": False, "errmsg": "未找到有效的 sku_id 与抢购价"}

        limit_num = int(args.get("limit_purchase_num", 0) or 0)
        payload: dict[str, Any] = {
            "product_id": pid,
            "title": str(args.get("title") or "限时抢购")[:50],
            "start_time": start_ts,
            "end_time": end_ts,
            "limited_discount_skus": sku_items,
            "is_limit_purchase": limit_num > 0,
        }
        if limit_num > 0:
            payload["limit_purchase_num"] = limit_num
        return await adapter.create_flash_sale(payload)

    async def handle_list_flash_sales(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        st = args.get("status")
        return await adapter.list_flash_sales(
            status=int(st) if st is not None else None,
            page_size=int(args.get("page_size", 20) or 20),
        )

    async def handle_stop_flash_sale(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return await adapter.stop_flash_sale(str(args.get("task_id") or ""))

    async def handle_list_pending_orders(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return await adapter.list_merchant_orders(
            status=int(args.get("status", 20) or 20),
            days=int(args.get("days", 7) or 7),
        )

    async def handle_ship_order(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return await adapter.ship_order(
            str(args.get("order_id") or ""),
            deliver_type=int(args.get("deliver_type", 1) or 1),
            delivery_id=str(args.get("courier") or ""),
            waybill_id=str(args.get("waybill_id") or ""),
        )

    async def handle_order_note(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return await adapter.update_order_merchant_notes(
            str(args.get("order_id") or ""),
            str(args.get("merchant_notes") or ""),
            tag_color=args.get("tag_color"),
        )

    async def handle_ops_patrol(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        if ops_scheduler is not None:
            return await ops_scheduler.run_ops_patrol(notify=bool(args.get("notify", False)))
        orders_res = await adapter.list_merchant_orders(status=20, days=7)
        return {
            "ok": True,
            "pending_orders_count": orders_res.get("count", 0),
            "orders": orders_res.get("orders", []),
        }

    async def handle_patrol_mute(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        from src.ops_scheduler import OpsScheduler

        if storage is None:
            return {"ok": False, "errmsg": "storage 未初始化"}
        act = str(args.get("action") or "list").strip().lower()
        pid = str(args.get("product_id") or "").strip()
        if act == "list":
            muted = OpsScheduler.get_muted_patrol_products(storage)
            return {"ok": True, "count": len(muted), "muted": list(muted.values())}
        if act == "mute":
            return OpsScheduler.mute_patrol_product(storage, pid, str(args.get("reason") or ""))
        if act == "unmute":
            return OpsScheduler.unmute_patrol_product(storage, pid)
        return {"ok": False, "errmsg": f"不支持的 action: {act}"}

    async def handle_alert_policy(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        from src.ops_scheduler import OpsScheduler

        if storage is None:
            return {"ok": False, "errmsg": "storage 未初始化"}
        act = str(args.get("action") or "get").strip().lower()
        if act == "get":
            return {"ok": True, "policy": OpsScheduler.get_alert_policy(storage)}
        if act == "reset":
            return OpsScheduler.reset_alert_policy(storage)
        if act == "update":
            fields = (
                "patrol_notify_enabled",
                "patrol_cooldown_hours",
                "urgent_only",
                "daily_brief_enabled",
                "quiet_hours_start",
                "quiet_hours_end",
            )
            patch = {k: args[k] for k in fields if k in args and args[k] is not None}
            return OpsScheduler.update_alert_policy(storage, patch)
        return {"ok": False, "errmsg": f"不支持的 action: {act}"}

    tools = [
        ToolSpec("staff_set_sku_cost", "[商家专属] 设置商品/SKU 成本价与最低毛利率底线（用于拦截亏本改价与发券）。", ToolDomain.INVENTORY, PermissionLevel.L2_WRITE_AUTO, StaffSetCostArgs, handle_set_cost, ("staff", "admin"), idempotent=True, tags=("inventory", "staff_only", "merchant_ops")),
        ToolSpec("staff_list_sku_costs", "[商家专属] 查询已设置的商品/SKU 成本价与毛利底线台账。", ToolDomain.INVENTORY, PermissionLevel.L0_READ_PUBLIC, StaffListCostsArgs, handle_list_costs, ("staff", "admin"), tags=("inventory", "staff_only", "merchant_ops")),
        ToolSpec("staff_create_coupon", "[商家专属] 创建并可选立即发布店铺/商品优惠券（自动执行最低毛利底线护栏校验）。", ToolDomain.INVENTORY, PermissionLevel.L2_WRITE_AUTO, StaffCreateCouponArgs, handle_create_coupon, ("staff", "admin"), idempotent=True, timeout_s=20.0, tags=("inventory", "write", "staff_only", "merchant_ops")),
        ToolSpec("staff_list_coupons", "[商家专属] 查询店铺优惠券列表及领用核销统计。", ToolDomain.INVENTORY, PermissionLevel.L0_READ_PUBLIC, StaffListCouponsArgs, handle_list_coupons, ("staff", "admin"), timeout_s=15.0, tags=("inventory", "staff_only", "merchant_ops")),
        ToolSpec("staff_update_coupon_status", "[商家专属] 发布(publish)/作废(invalid)/删除(delete)指定优惠券。", ToolDomain.INVENTORY, PermissionLevel.L2_WRITE_AUTO, StaffUpdateCouponStatusArgs, handle_update_coupon_status, ("staff", "admin"), idempotent=True, tags=("inventory", "write", "staff_only", "merchant_ops")),
        ToolSpec("staff_create_flash_sale", "[商家专属] 创建商品限时抢购/秒杀活动（自动校验抢购价毛利底线）。", ToolDomain.INVENTORY, PermissionLevel.L2_WRITE_AUTO, StaffCreateFlashSaleArgs, handle_create_flash_sale, ("staff", "admin"), idempotent=True, timeout_s=15.0, max_arg_str_len=4000, tags=("inventory", "write", "staff_only", "merchant_ops")),
        ToolSpec("staff_list_flash_sales", "[商家专属] 查询限时抢购活动列表。", ToolDomain.INVENTORY, PermissionLevel.L0_READ_PUBLIC, StaffListFlashSalesArgs, handle_list_flash_sales, ("staff", "admin"), tags=("inventory", "staff_only", "merchant_ops")),
        ToolSpec("staff_stop_flash_sale", "[商家专属] 提前停止进行中的限时抢购任务。", ToolDomain.INVENTORY, PermissionLevel.L2_WRITE_AUTO, StaffStopFlashSaleArgs, handle_stop_flash_sale, ("staff", "admin"), idempotent=True, tags=("inventory", "write", "staff_only", "merchant_ops")),
        ToolSpec("staff_list_pending_orders", "[商家专属] 查询店铺近7天待发货/待收货/待付款订单列表（商家全店视角）。", ToolDomain.INVENTORY, PermissionLevel.L0_READ_PUBLIC, StaffPendingOrdersArgs, handle_list_pending_orders, ("staff", "admin"), timeout_s=20.0, tags=("inventory", "staff_only", "merchant_ops")),
        ToolSpec("staff_ship_order", "[商家专属] 执行订单发货（支持快递单号发货 deliver_type=1 或虚拟服务免物流发货 deliver_type=3）。", ToolDomain.INVENTORY, PermissionLevel.L2_WRITE_AUTO, StaffShipOrderArgs, handle_ship_order, ("staff", "admin"), idempotent=True, timeout_s=15.0, tags=("inventory", "write", "staff_only", "merchant_ops")),
        ToolSpec("staff_update_order_note", "[商家专属] 更新订单商家内部备注与标旗颜色。", ToolDomain.INVENTORY, PermissionLevel.L2_WRITE_AUTO, StaffOrderNoteArgs, handle_order_note, ("staff", "admin"), idempotent=True, tags=("inventory", "write", "staff_only", "merchant_ops")),
        ToolSpec("staff_run_ops_patrol", "[商家专属] 立即执行超时未发货订单与低库存商品巡检报告。", ToolDomain.INVENTORY, PermissionLevel.L0_READ_PUBLIC, StaffOpsPatrolArgs, handle_ops_patrol, ("staff", "admin"), timeout_s=20.0, tags=("inventory", "staff_only", "merchant_ops")),
        ToolSpec("staff_manage_patrol_mute", "[商家专属] 忽略(mute)、恢复(unmute)或查看(list)巡检预警静音商品清单。", ToolDomain.INVENTORY, PermissionLevel.L2_WRITE_AUTO, StaffPatrolMuteArgs, handle_patrol_mute, ("staff", "admin"), idempotent=True, tags=("ops", "staff_only", "merchant_ops")),
        ToolSpec("staff_manage_alert_policy", "[商家专属] 查看(get)、修改(update)或重置(reset)后台定时巡检告警冷却小时数、仅紧急事项推送、每日早报开关与免打扰时段（硬生效控制）。", ToolDomain.INVENTORY, PermissionLevel.L2_WRITE_AUTO, StaffAlertPolicyArgs, handle_alert_policy, ("staff", "admin"), idempotent=True, tags=("ops", "staff_only", "merchant_ops")),
    ]
    for spec in tools:
        registry.register(spec)
