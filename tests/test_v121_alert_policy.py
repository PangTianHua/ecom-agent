from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import app as app_mod
from src.agent.permissions import PermissionPolicyEngine
from src.agent.state import BuyerRuntimeContext
from src.agent.tools import build_default_tool_registry
from src.channels.mock_shop import MockShopAdapter
from src.config import load_settings
from src.ops_scheduler import OpsScheduler
from src.storage import Storage


class _StubNotifier:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def notify_ops_event(self, *, kind: str, title: str, body: str, extra: dict | None = None) -> None:
        self.events.append({"kind": kind, "title": title, "body": body, "extra": extra or {}})


class TestV121AlertPolicy(unittest.TestCase):
    def _build_scheduler(self, tmp: Path) -> tuple[OpsScheduler, Storage, MockShopAdapter, _StubNotifier]:
        storage = Storage(tmp / "test.db")
        adapter = MockShopAdapter()
        notifier = _StubNotifier()
        settings = load_settings()

        async def _brief() -> dict:
            return {"brief_markdown": "今日经营简报内容"}

        sched = OpsScheduler(
            storage=storage,
            adapter=adapter,
            notifier=notifier,  # type: ignore[arg-type]
            settings=settings,
            brief_builder=_brief,
        )
        return sched, storage, adapter, notifier

    def test_alert_policy_crud_and_quiet_hours(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, storage, _, _ = self._build_scheduler(Path(td))
            default_p = OpsScheduler.get_alert_policy(storage)
            self.assertTrue(default_p["patrol_notify_enabled"])
            self.assertEqual(default_p["patrol_cooldown_hours"], 6.0)
            self.assertFalse(default_p["urgent_only"])
            self.assertTrue(default_p["daily_brief_enabled"])

            # 只填一半免打扰时间应校验失败
            bad = OpsScheduler.update_alert_policy(storage, {"quiet_hours_start": "22:00"})
            self.assertFalse(bad["ok"])

            ok = OpsScheduler.update_alert_policy(
                storage,
                {
                    "patrol_cooldown_hours": 24.0,
                    "urgent_only": True,
                    "daily_brief_enabled": False,
                    "quiet_hours_start": "22:00",
                    "quiet_hours_end": "09:00",
                },
            )
            self.assertTrue(ok["ok"])
            p = ok["policy"]
            self.assertEqual(p["patrol_cooldown_hours"], 24.0)
            self.assertTrue(p["urgent_only"])
            self.assertFalse(p["daily_brief_enabled"])

            # 跨午夜免打扰时段判断
            self.assertTrue(OpsScheduler.is_in_quiet_hours(p, datetime(2026, 12, 25, 23, 30)))
            self.assertTrue(OpsScheduler.is_in_quiet_hours(p, datetime(2026, 12, 25, 8, 59)))
            self.assertFalse(OpsScheduler.is_in_quiet_hours(p, datetime(2026, 12, 25, 9, 0)))
            self.assertFalse(OpsScheduler.is_in_quiet_hours(p, datetime(2026, 12, 25, 14, 0)))

            # reset 恢复默认
            r = OpsScheduler.reset_alert_policy(storage)
            self.assertTrue(r["ok"])
            self.assertEqual(r["policy"]["patrol_cooldown_hours"], 6.0)
            self.assertEqual(r["policy"]["quiet_hours_start"], "")

    def test_patrol_runtime_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched, storage, adapter, notifier = self._build_scheduler(Path(td))

            async def _fake_orders_none(**kwargs):
                return {"orders": []}

            async def _fake_products_low(**kwargs):
                if kwargs.get("status") == 5:
                    return [{"product_id": "P_LOW", "name": "低库存商品", "stock": {"default": 1}}]
                return []

            with mock.patch.object(adapter, "list_merchant_orders", side_effect=_fake_orders_none), \
                 mock.patch.object(adapter, "list_products", side_effect=_fake_products_low):
                # 1. patrol_notify_enabled=False 抑制推送
                OpsScheduler.update_alert_policy(storage, {"patrol_notify_enabled": False})
                r1 = asyncio.run(sched.run_ops_patrol(notify=True))
                self.assertFalse(r1["alert_sent"])
                self.assertEqual(r1["alert_suppressed_reason"], "patrol_notify_disabled")

                # 2. urgent_only=True 仅低库存时不推
                OpsScheduler.update_alert_policy(storage, {"patrol_notify_enabled": True, "urgent_only": True})
                r2 = asyncio.run(sched.run_ops_patrol(notify=True))
                self.assertFalse(r2["alert_sent"])
                self.assertEqual(r2["alert_suppressed_reason"], "urgent_only_no_overdue")

                # 3. 24h 冷却动态生效
                OpsScheduler.update_alert_policy(storage, {"urgent_only": False, "patrol_cooldown_hours": 24.0})
                storage.set_setting("last_ops_patrol_alert_ts", str(int(time.time()) - 10 * 3600))
                r3 = asyncio.run(sched.run_ops_patrol(notify=True))
                self.assertFalse(r3["alert_sent"])
                self.assertEqual(r3["alert_suppressed_reason"], "cooldown")

                # 4. daily_brief_enabled=False 抑制早报
                OpsScheduler.update_alert_policy(storage, {"daily_brief_enabled": False})
                with mock.patch("src.ops_scheduler.datetime") as fake_dt:
                    fake_dt.now.return_value = datetime(2026, 12, 25, sched.settings.daily_brief_hour, 5)
                    asyncio.run(sched._maybe_send_daily_brief())
                self.assertEqual(len(notifier.events), 0)

            # 5. urgent_only=True 且存在超时未发货订单时放行，且正文不含低库存细节
            overdue_ts = int(time.time()) - 48 * 3600

            async def _fake_orders_overdue(**kwargs):
                return {"orders": [{"order_id": "ORD_OVERDUE_1", "create_time": overdue_ts, "order_price_yuan": 199.0}]}

            with mock.patch.object(adapter, "list_merchant_orders", side_effect=_fake_orders_overdue), \
                 mock.patch.object(adapter, "list_products", side_effect=_fake_products_low):
                OpsScheduler.update_alert_policy(storage, {"urgent_only": True, "patrol_cooldown_hours": 24.0})
                storage.set_setting("last_ops_patrol_alert_ts", "0")
                r5 = asyncio.run(sched.run_ops_patrol(notify=True))
                self.assertTrue(r5["alert_sent"])
                self.assertEqual(len(notifier.events), 1)
                self.assertIn("ORD_OVERDUE_1", notifier.events[0]["body"])
                self.assertNotIn("低库存商品", notifier.events[0]["body"])

    def test_tool_rbac_and_router(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched, storage, adapter, _ = self._build_scheduler(Path(td))
            reg = build_default_tool_registry(adapter, None, storage=storage, ops_scheduler=sched)
            spec = reg.get("staff_manage_alert_policy")
            self.assertIsNotNone(spec)
            assert spec is not None

            policy = PermissionPolicyEngine()
            buyer_ctx = BuyerRuntimeContext(
                channel="mock",
                buyer_id="buyer_1",
                actor_role="buyer",
            )
            dec = policy.authorize_tool_call(spec, {"action": "get"}, buyer_ctx, [])
            self.assertFalse(dec.allowed, msg=dec.reason)

            # 动态域路由器命中「减少发提示的次数」
            routed = policy.select_staff_allowed_tools("减少发提示的次数", reg)
            self.assertIn("staff_manage_alert_policy", routed)
            self.assertIn("staff_manage_patrol_mute", routed)

            # 工具执行 update / get / reset
            staff_ctx = BuyerRuntimeContext(
                channel="feishu",
                buyer_id="boss_1",
                actor_role="admin",
            )
            u_res = asyncio.run(
                spec.handler(
                    {"action": "update", "patrol_cooldown_hours": 12.0, "urgent_only": True},
                    staff_ctx,
                )
            )
            self.assertTrue(u_res["ok"])
            self.assertEqual(u_res["policy"]["patrol_cooldown_hours"], 12.0)

            g_res = asyncio.run(spec.handler({"action": "get"}, staff_ctx))
            self.assertTrue(g_res["ok"])
            self.assertTrue(g_res["policy"]["urgent_only"])

            r_res = asyncio.run(spec.handler({"action": "reset"}, staff_ctx))
            self.assertTrue(r_res["ok"])
            self.assertEqual(r_res["policy"]["patrol_cooldown_hours"], 6.0)

    def test_alert_policy_rest_routes_and_health(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sched, storage, _, _ = self._build_scheduler(Path(td))
            with mock.patch.object(app_mod, "storage", storage), \
                 mock.patch.object(app_mod, "ops_scheduler", sched):
                with TestClient(app_mod.app) as client:
                    h = client.get("/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertEqual(h.json()["version"], "1.2.1")
                    self.assertEqual(h.json()["active_tools"], 62)

                    # 公网未鉴权拦截
                    unauth = client.get("/api/staff/ops/alert-policy", headers={"X-Forwarded-For": "8.8.8.8"})
                    self.assertIn(unauth.status_code, (401, 403))

                    # 本地鉴权读写
                    r_get = client.get("/api/staff/ops/alert-policy")
                    self.assertEqual(r_get.status_code, 200)
                    self.assertEqual(r_get.json()["policy"]["patrol_cooldown_hours"], 6.0)

                    r_post = client.post(
                        "/api/staff/ops/alert-policy",
                        json={
                            "patrol_cooldown_hours": 24.0,
                            "urgent_only": True,
                            "quiet_hours_start": "22:00",
                            "quiet_hours_end": "09:00",
                        },
                    )
                    self.assertEqual(r_post.status_code, 200)
                    self.assertTrue(r_post.json()["policy"]["urgent_only"])

                    r_bad = client.post(
                        "/api/staff/ops/alert-policy",
                        json={"quiet_hours_start": "22:00", "quiet_hours_end": ""},
                    )
                    self.assertEqual(r_bad.status_code, 400)

                    r_reset = client.post("/api/staff/ops/alert-policy", json={"reset": True})
                    self.assertEqual(r_reset.status_code, 200)
                    self.assertFalse(r_reset.json()["policy"]["urgent_only"])


if __name__ == "__main__":
    unittest.main()
