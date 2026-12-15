from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from typing import Any, Awaitable, Callable

from src.channels.base import ChannelAdapter
from src.config import Settings
from src.notifier import StaffNotifier
from src.storage import Storage, today_str


class OpsScheduler:
    """
    后台运营巡检与每日早报调度器：
    1. 定时巡检「超时未发货订单」与「低库存售罄风险 SKU」（带 6 小时告警冷却去重，不刷屏）；
    2. 每日固定时段（DAILY_BRIEF_HOUR）自动生成一次经营早报并推送飞书卡片（kv_settings 持久化防重）。
    """

    ALERT_COOLDOWN_SECONDS = 6 * 3600.0
    MUTED_PATROL_KEY = "ops_patrol_muted_products"

    @classmethod
    def get_muted_patrol_products(cls, storage: Storage) -> dict[str, dict[str, Any]]:
        raw = storage.get_setting(cls.MUTED_PATROL_KEY, "{}") or "{}"
        try:
            loaded = json.loads(raw)
            return dict(loaded) if isinstance(loaded, dict) else {}
        except Exception:
            return {}

    @classmethod
    def mute_patrol_product(cls, storage: Storage, product_id: str, reason: str = "") -> dict[str, Any]:
        pid = str(product_id or "").strip()
        if not pid:
            return {"ok": False, "errmsg": "缺少 product_id"}
        muted = cls.get_muted_patrol_products(storage)
        muted[pid] = {
            "product_id": pid,
            "reason": str(reason or "管理员静音预警").strip()[:200],
            "muted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        storage.set_setting(cls.MUTED_PATROL_KEY, json.dumps(muted, ensure_ascii=False))
        return {"ok": True, "product_id": pid, "muted": muted[pid], "total_muted": len(muted)}

    @classmethod
    def unmute_patrol_product(cls, storage: Storage, product_id: str) -> dict[str, Any]:
        pid = str(product_id or "").strip()
        if not pid:
            return {"ok": False, "errmsg": "缺少 product_id"}
        muted = cls.get_muted_patrol_products(storage)
        existed = pid in muted
        muted.pop(pid, None)
        storage.set_setting(cls.MUTED_PATROL_KEY, json.dumps(muted, ensure_ascii=False))
        return {"ok": True, "product_id": pid, "removed": existed, "total_muted": len(muted)}

    def __init__(
        self,
        *,
        storage: Storage,
        adapter: ChannelAdapter,
        notifier: StaffNotifier,
        settings: Settings,
        brief_builder: Callable[[], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        self.storage = storage
        self.adapter = adapter
        self.notifier = notifier
        self.settings = settings
        self.brief_builder = brief_builder
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

    async def run_ops_patrol(self, *, notify: bool = False) -> dict[str, Any]:
        now = time.time()
        alert_cutoff = now - float(self.settings.unshipped_alert_hours) * 3600.0
        low_thresh = int(self.settings.low_stock_threshold)

        orders_res = await self.adapter.list_merchant_orders(status=20, days=7, page_size=30)
        pending_orders = orders_res.get("orders") or []
        overdue_orders: list[dict[str, Any]] = []
        for o in pending_orders:
            ct = int(o.get("create_time", 0) or 0)
            if ct > 0 and ct <= alert_cutoff:
                age_hours = round((now - ct) / 3600.0, 1)
                overdue_orders.append(
                    {
                        "order_id": str(o.get("order_id") or ""),
                        "age_hours": age_hours,
                        "order_price_yuan": o.get("order_price_yuan", o.get("amount", 0.0)),
                        "delivery_area": o.get("delivery_area", ""),
                    }
                )

        muted_map = self.get_muted_patrol_products(self.storage)
        muted_ids = set(muted_map.keys())

        products = await self.adapter.list_products(status=5, page_size=30)
        low_stock_items: list[dict[str, Any]] = []
        for p in products:
            pid = str(p.get("product_id") or "")
            if pid in muted_ids:
                continue
            name = str(p.get("name") or pid)
            stock_map = p.get("stock") or {}
            low_skus = {k: v for k, v in stock_map.items() if isinstance(v, (int, float)) and v <= low_thresh}
            if low_skus:
                low_stock_items.append({"product_id": pid, "name": name, "low_skus": low_skus})

        draft_products = await self.adapter.list_products(status=0, page_size=30)
        audit_failed_products: list[dict[str, Any]] = []
        for dp in draft_products:
            if int(dp.get("edit_status", 0) or 0) == 3:
                pid = str(dp.get("product_id") or "")
                if pid in muted_ids:
                    continue
                name = str(dp.get("name") or pid)
                recs = self.storage.list_product_audit_records(pid, limit=1) if pid else []
                latest_reason = str(recs[0].get("reason") or "") if recs else ""
                audit_failed_products.append(
                    {
                        "product_id": pid,
                        "name": name,
                        "latest_reason": latest_reason or "未收到回调原因，可调用审核诊断工具排查",
                    }
                )

        result = {
            "ok": True,
            "pending_orders_count": len(pending_orders),
            "overdue_orders_count": len(overdue_orders),
            "overdue_orders": overdue_orders[:10],
            "low_stock_threshold": low_thresh,
            "low_stock_count": len(low_stock_items),
            "low_stock_items": low_stock_items[:10],
            "audit_failed_count": len(audit_failed_products),
            "audit_failed_products": audit_failed_products[:10],
            "muted_count": len(muted_ids),
            "muted_product_ids": sorted(muted_ids),
            "alert_sent": False,
        }
        self.storage.add_event(
            "ops_patrol_completed",
            "ops_scheduler",
            {
                "pending_orders": len(pending_orders),
                "overdue_orders": len(overdue_orders),
                "low_stock_count": len(low_stock_items),
                "audit_failed_count": len(audit_failed_products),
            },
        )

        if notify and (overdue_orders or low_stock_items or audit_failed_products):
            last_ts = float(self.storage.get_setting("last_ops_patrol_alert_ts", "0") or "0")
            if now - last_ts >= self.ALERT_COOLDOWN_SECONDS:
                lines = []
                if overdue_orders:
                    lines.append(f"• **超时未发货订单（>{self.settings.unshipped_alert_hours:.0f}h）**：共 **{len(overdue_orders)}** 笔")
                    for item in overdue_orders[:3]:
                        lines.append(f"  - `{item['order_id']}`（已等待 {item['age_hours']}h，¥{item['order_price_yuan']}）")
                if low_stock_items:
                    lines.append(f"• **低库存预警（≤{low_thresh} 件）**：共 **{len(low_stock_items)}** 款商品")
                    for item in low_stock_items[:3]:
                        lines.append(f"  - {item['name']}（`{item['product_id']}`）：{item['low_skus']}")
                if audit_failed_products:
                    lines.append(f"• **审核失败待整改商品（edit_status=3）**：共 **{len(audit_failed_products)}** 款")
                    for item in audit_failed_products[:3]:
                        lines.append(f"  - {item['name']}（`{item['product_id']}`）：{item['latest_reason'][:80]}")
                lines.append("\n💡 可直接回复「全部解决」自动补库并诊断，或回复「删除 <商品ID>」/「忽略预警 <商品ID>」")
                await self.notifier.notify_ops_event(
                    kind="ops_alert",
                    title="店铺履约、库存与商品审核巡检预警",
                    body="\n".join(lines),
                    extra={
                        "overdue": len(overdue_orders),
                        "low_stock": len(low_stock_items),
                        "audit_failed": len(audit_failed_products),
                    },
                )
                self.storage.set_setting("last_ops_patrol_alert_ts", str(int(now)))
                result["alert_sent"] = True

        return result

    async def _maybe_send_daily_brief(self) -> None:
        if self.brief_builder is None:
            return
        cur_hour = datetime.now().hour
        if cur_hour != int(self.settings.daily_brief_hour):
            return
        day = today_str()
        if self.storage.get_setting("last_daily_brief_day", "") == day:
            return
        brief = await self.brief_builder()
        md = str(brief.get("brief_markdown") or "").strip()
        if md:
            await self.notifier.notify_ops_event(
                kind="ops_info",
                title=f"微信小店每日经营早报 · {day}",
                body=md,
                extra={"day": day},
            )
            self.storage.set_setting("last_daily_brief_day", day)

    async def _loop(self) -> None:
        assert self._stop_event is not None
        # 启动后先延迟 60s，避免单元测试 TestClient lifespan 触发外部巡检请求
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=60.0)
            return
        except asyncio.TimeoutError:
            pass

        interval_s = max(60.0, float(self.settings.ops_patrol_interval_minutes) * 60.0)
        while not self._stop_event.is_set():
            try:
                await self.run_ops_patrol(notify=True)
                await self._maybe_send_daily_brief()
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval_s)
                break
            except asyncio.TimeoutError:
                continue

    async def startup(self) -> None:
        if not self.settings.enable_ops_scheduler:
            return
        if self._task is None or self._task.done():
            self._stop_event = asyncio.Event()
            self._task = asyncio.create_task(self._loop())

    async def shutdown(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
