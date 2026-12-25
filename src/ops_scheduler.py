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
    ALERT_POLICY_KEY = "ops_alert_policy"
    DEFAULT_ALERT_POLICY: dict[str, Any] = {
        "patrol_notify_enabled": True,     # 后台巡检是否允许主动推送飞书预警卡片
        "patrol_cooldown_hours": 6.0,      # 巡检告警冷却小时数（1.0 ~ 168.0，覆盖固定 6h）
        "urgent_only": False,              # True 时后台巡检仅推送超时未发货订单，不推普通低库存/审核失败
        "daily_brief_enabled": True,       # 是否自动推送每日经营早报
        "quiet_hours_start": "",           # 免打扰开始时间 HH:MM（如 "22:00"，空串表示关闭）
        "quiet_hours_end": "",             # 免打扰结束时间 HH:MM（如 "09:00"，空串表示关闭）
    }

    @staticmethod
    def _parse_hhmm(raw: str) -> int | None:
        s = str(raw or "").strip()
        if not s:
            return None
        parts = s.split(":")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            return None
        if len(parts[0]) != 2 or len(parts[1]) != 2:
            return None
        hh, mm = int(parts[0]), int(parts[1])
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return hh * 60 + mm
        return None

    @classmethod
    def get_alert_policy(cls, storage: Storage) -> dict[str, Any]:
        policy = dict(cls.DEFAULT_ALERT_POLICY)
        raw = storage.get_setting(cls.ALERT_POLICY_KEY, "{}") or "{}"
        try:
            loaded = json.loads(raw)
        except Exception:
            return policy
        if not isinstance(loaded, dict):
            return policy
        for key in ("patrol_notify_enabled", "urgent_only", "daily_brief_enabled"):
            if key in loaded and isinstance(loaded[key], bool):
                policy[key] = loaded[key]
        if "patrol_cooldown_hours" in loaded:
            try:
                val = float(loaded["patrol_cooldown_hours"])
                if 1.0 <= val <= 168.0:
                    policy["patrol_cooldown_hours"] = round(val, 2)
            except Exception:
                pass
        qs = str(loaded.get("quiet_hours_start") or "").strip()
        qe = str(loaded.get("quiet_hours_end") or "").strip()
        if qs and qe and cls._parse_hhmm(qs) is not None and cls._parse_hhmm(qe) is not None:
            policy["quiet_hours_start"] = qs
            policy["quiet_hours_end"] = qe
        return policy

    @classmethod
    def update_alert_policy(cls, storage: Storage, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            return {"ok": False, "errmsg": "策略参数必须为对象"}
        merged = cls.get_alert_policy(storage)
        for key in ("patrol_notify_enabled", "urgent_only", "daily_brief_enabled"):
            if key in patch and patch[key] is not None:
                merged[key] = bool(patch[key])
        if "patrol_cooldown_hours" in patch and patch["patrol_cooldown_hours"] is not None:
            try:
                val = float(patch["patrol_cooldown_hours"])
            except Exception:
                return {"ok": False, "errmsg": "patrol_cooldown_hours 必须是数字"}
            if not (1.0 <= val <= 168.0):
                return {"ok": False, "errmsg": "patrol_cooldown_hours 需在 1.0 ~ 168.0 小时之间"}
            merged["patrol_cooldown_hours"] = round(val, 2)
        if "quiet_hours_start" in patch and patch["quiet_hours_start"] is not None:
            qs = str(patch["quiet_hours_start"]).strip()
            if qs and cls._parse_hhmm(qs) is None:
                return {"ok": False, "errmsg": "quiet_hours_start 格式需为 HH:MM（00:00~23:59）或空串"}
            merged["quiet_hours_start"] = qs
        if "quiet_hours_end" in patch and patch["quiet_hours_end"] is not None:
            qe = str(patch["quiet_hours_end"]).strip()
            if qe and cls._parse_hhmm(qe) is None:
                return {"ok": False, "errmsg": "quiet_hours_end 格式需为 HH:MM（00:00~23:59）或空串"}
            merged["quiet_hours_end"] = qe
        if bool(merged["quiet_hours_start"]) != bool(merged["quiet_hours_end"]):
            return {"ok": False, "errmsg": "免打扰时段需同时设置开始与结束时间（或同时清空）"}
        storage.set_setting(cls.ALERT_POLICY_KEY, json.dumps(merged, ensure_ascii=False))
        return {"ok": True, "policy": merged}

    @classmethod
    def reset_alert_policy(cls, storage: Storage) -> dict[str, Any]:
        default_policy = dict(cls.DEFAULT_ALERT_POLICY)
        storage.set_setting(cls.ALERT_POLICY_KEY, json.dumps(default_policy, ensure_ascii=False))
        return {"ok": True, "policy": default_policy}

    @classmethod
    def is_in_quiet_hours(cls, policy: dict[str, Any], now_dt: datetime | None = None) -> bool:
        start_m = cls._parse_hhmm(str(policy.get("quiet_hours_start") or ""))
        end_m = cls._parse_hhmm(str(policy.get("quiet_hours_end") or ""))
        if start_m is None or end_m is None or start_m == end_m:
            return False
        dt = now_dt or datetime.now()
        cur_m = dt.hour * 60 + dt.minute
        if start_m > end_m:
            return cur_m >= start_m or cur_m < end_m
        return start_m <= cur_m < end_m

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

        policy = self.get_alert_policy(self.storage)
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
            "alert_policy": policy,
            "alert_sent": False,
            "alert_suppressed_reason": "",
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
            if not policy["patrol_notify_enabled"]:
                result["alert_suppressed_reason"] = "patrol_notify_disabled"
            elif policy["urgent_only"] and not overdue_orders:
                result["alert_suppressed_reason"] = "urgent_only_no_overdue"
            elif self.is_in_quiet_hours(policy) and not overdue_orders:
                result["alert_suppressed_reason"] = "quiet_hours"
            else:
                cooldown_s = max(3600.0, float(policy["patrol_cooldown_hours"]) * 3600.0)
                last_ts = float(self.storage.get_setting("last_ops_patrol_alert_ts", "0") or "0")
                if now - last_ts < cooldown_s:
                    result["alert_suppressed_reason"] = "cooldown"
                else:
                    urgent_only = bool(policy["urgent_only"])
                    lines = []
                    if overdue_orders:
                        lines.append(f"• **超时未发货订单（>{self.settings.unshipped_alert_hours:.0f}h）**：共 **{len(overdue_orders)}** 笔")
                        for item in overdue_orders[:3]:
                            lines.append(f"  - `{item['order_id']}`（已等待 {item['age_hours']}h，¥{item['order_price_yuan']}）")
                    if not urgent_only and low_stock_items:
                        lines.append(f"• **低库存预警（≤{low_thresh} 件）**：共 **{len(low_stock_items)}** 款商品")
                        for item in low_stock_items[:3]:
                            lines.append(f"  - {item['name']}（`{item['product_id']}`）：{item['low_skus']}")
                    if not urgent_only and audit_failed_products:
                        lines.append(f"• **审核失败待整改商品（edit_status=3）**：共 **{len(audit_failed_products)}** 款")
                        for item in audit_failed_products[:3]:
                            lines.append(f"  - {item['name']}（`{item['product_id']}`）：{item['latest_reason'][:80]}")
                    lines.append("\n💡 可直接回复「全部解决」自动补库并诊断，或回复「删除 <商品ID>」/「忽略预警 <商品ID>」")
                    await self.notifier.notify_ops_event(
                        kind="ops_alert",
                        title="店铺履约超时紧急预警" if urgent_only else "店铺履约、库存与商品审核巡检预警",
                        body="\n".join(lines),
                        extra={
                            "overdue": len(overdue_orders),
                            "low_stock": 0 if urgent_only else len(low_stock_items),
                            "audit_failed": 0 if urgent_only else len(audit_failed_products),
                        },
                    )
                    self.storage.set_setting("last_ops_patrol_alert_ts", str(int(now)))
                    result["alert_sent"] = True

        return result

    async def _maybe_send_daily_brief(self) -> None:
        if self.brief_builder is None:
            return
        policy = self.get_alert_policy(self.storage)
        if not policy["daily_brief_enabled"] or self.is_in_quiet_hours(policy):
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
