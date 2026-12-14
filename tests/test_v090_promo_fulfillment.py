import asyncio
import dataclasses
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from src.agent.margin_guard import MarginGuardrail
from src.agent.permissions import PermissionPolicyEngine
from src.agent.state import BuyerRuntimeContext
from src.agent.tools import build_default_tool_registry
from src.channels.mock_shop import MockShopAdapter
from src.config import settings as global_settings
from src.notifier import StaffNotifier
from src.ops_scheduler import OpsScheduler
from src.rag import LocalKnowledgeRAG
from src.storage import Storage


class TestV090PromoFulfillment(unittest.TestCase):
    def test_sku_cost_crud_and_margin_guardrail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            storage = Storage(Path(td) / "test.db")
            guard = MarginGuardrail(storage, default_min_margin_pct=15.0)

            rec = storage.upsert_sku_cost("P001", 60.0, min_margin_pct=20.0, note="纯棉T恤成本")
            self.assertEqual(rec["cost_yuan"], 60.0)
            self.assertEqual(rec["min_margin_pct"], 20.0)

            # 成本60、底线20% -> 安全最低价75.0；65元毛利率仅7.69%应拦截
            bad = guard.check_price("P001", 65.0)
            self.assertTrue(bad["blocked"])
            self.assertEqual(bad["min_safe_price_yuan"], 75.0)

            # 80元毛利率25% -> 放行
            ok = guard.check_price("P001", 80.0)
            self.assertTrue(ok["ok"])
            self.assertFalse(ok["blocked"])

            # 优惠券直减 20 元：89 - 20 = 69 < 75 -> 拦截
            c_bad = guard.check_coupon_discount({"P001": 89.0}, coupon_type=4, discount_fee_yuan=20.0)
            self.assertTrue(c_bad["blocked"])

            # 优惠券满减 10 元：89 - 10 = 79 >= 75 -> 放行
            c_ok = guard.check_coupon_discount({"P001": 89.0}, coupon_type=2, discount_fee_yuan=10.0, threshold_yuan=80.0)
            self.assertTrue(c_ok["ok"])

            self.assertTrue(storage.delete_sku_cost("P001"))
            self.assertIsNone(storage.get_sku_cost("P001"))

    def test_mock_coupons_flash_sales_and_fulfillment_tools(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                storage = Storage(root / "test.db")
                adapter = MockShopAdapter()
                rag = LocalKnowledgeRAG(root / "kb.json")
                registry = build_default_tool_registry(adapter, rag, storage=storage, default_min_margin_pct=15.0)
                staff_ctx = BuyerRuntimeContext(buyer_id="staff_ops:admin", actor_role="staff")

                # 设置 P001 成本 60 元，最低毛利 20%
                await registry.get("staff_set_sku_cost").handler(
                    {"product_id": "P001", "cost_yuan": 60.0, "min_margin_pct": 20.0},
                    staff_ctx,
                )

                # 1. 创建折扣过深商品券（打 7 折：89 * 0.7 = 62.3 < 75）应被毛利护栏拦截
                bad_cpn = await registry.get("staff_create_coupon").handler(
                    {
                        "name": "7折亏本券",
                        "coupon_type": "product_discount",
                        "discount_rate": 0.7,
                        "product_ids": ["P001"],
                    },
                    staff_ctx,
                )
                self.assertFalse(bad_cpn["ok"])
                self.assertTrue(bad_cpn.get("margin_blocked"))

                # 2. 创建合理满减券并自动生效
                ok_cpn = await registry.get("staff_create_coupon").handler(
                    {
                        "name": "满80减10",
                        "coupon_type": "product_full_reduce",
                        "discount_fee_yuan": 10.0,
                        "threshold_yuan": 80.0,
                        "product_ids": ["P001"],
                        "auto_publish": True,
                    },
                    staff_ctx,
                )
                self.assertTrue(ok_cpn["ok"])
                self.assertTrue(ok_cpn["published"])
                lst_cpn = await registry.get("staff_list_coupons").handler({"status": 2}, staff_ctx)
                self.assertEqual(lst_cpn["total_num"], 1)

                # 3. 限时抢购：低于毛利底线拦截 + 合理价放行 + 停止
                bad_fs = await registry.get("staff_create_flash_sale").handler(
                    {
                        "product_id": "P001",
                        "title": "亏本秒杀",
                        "skus_json": json.dumps([{"sku_id": "S001", "sale_price_yuan": 55.0, "sale_stock": 5}]),
                    },
                    staff_ctx,
                )
                self.assertFalse(bad_fs["ok"])
                self.assertTrue(bad_fs.get("margin_blocked"))

                ok_fs = await registry.get("staff_create_flash_sale").handler(
                    {
                        "product_id": "P001",
                        "title": "会员秒杀",
                        "skus_json": json.dumps([{"sku_id": "S001", "sale_price_yuan": 79.0, "sale_stock": 10}]),
                    },
                    staff_ctx,
                )
                self.assertTrue(ok_fs["ok"])
                stop_fs = await registry.get("staff_stop_flash_sale").handler({"task_id": ok_fs["task_id"]}, staff_ctx)
                self.assertTrue(stop_fs["ok"])

                # 4. 待发货订单查询、备注与发货
                pending = await registry.get("staff_list_pending_orders").handler({"status": 20, "days": 7}, staff_ctx)
                self.assertGreaterEqual(pending["count"], 1)
                oid = pending["orders"][0]["order_id"]

                note_res = await registry.get("staff_update_order_note").handler(
                    {"order_id": oid, "merchant_notes": "加急发出", "tag_color": 1}, staff_ctx
                )
                self.assertTrue(note_res["ok"])

                ship_res = await registry.get("staff_ship_order").handler(
                    {"order_id": oid, "deliver_type": 1, "courier": "顺丰", "waybill_id": "SF999888777"},
                    staff_ctx,
                )
                self.assertTrue(ship_res["ok"])
                self.assertEqual(ship_res["delivery_id"], "SF")

        asyncio.run(_run())

    def test_ops_scheduler_patrol_and_cooldown(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                storage = Storage(root / "test.db")
                adapter = MockShopAdapter()
                notifier = StaffNotifier(enable_local_os_notify=False)
                s = dataclasses.replace(
                    global_settings,
                    data_dir=root,
                    unshipped_alert_hours=24.0,
                    low_stock_threshold=5,
                )
                scheduler = OpsScheduler(storage=storage, adapter=adapter, notifier=notifier, settings=s)

                sent: list[dict[str, str]] = []

                async def _fake_notify(*, kind="ops_info", title="", body="", extra=None):
                    sent.append({"kind": kind, "title": title, "body": body})

                with mock.patch.object(notifier, "notify_ops_event", side_effect=_fake_notify):
                    # Mock 中 ORD20261206002 创建于 30h 前（>24h）且 P001 存在库存 <= 5 的 SKU
                    r1 = await scheduler.run_ops_patrol(notify=True)
                    self.assertTrue(r1["ok"])
                    self.assertGreaterEqual(r1["overdue_orders_count"], 1)
                    self.assertGreaterEqual(r1["low_stock_count"], 1)
                    self.assertTrue(r1["alert_sent"])
                    self.assertEqual(len(sent), 1)

                    # 6 小时冷却期内再次巡检不重复推送
                    r2 = await scheduler.run_ops_patrol(notify=True)
                    self.assertFalse(r2["alert_sent"])
                    self.assertEqual(len(sent), 1)

        asyncio.run(_run())

    def test_rbac_blocks_buyer_from_all_v090_tools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            storage = Storage(root / "test.db")
            adapter = MockShopAdapter()
            rag = LocalKnowledgeRAG(root / "kb.json")
            registry = build_default_tool_registry(adapter, rag, storage=storage)
            policy = PermissionPolicyEngine()

            v090_tools = (
                "staff_set_sku_cost",
                "staff_list_sku_costs",
                "staff_create_coupon",
                "staff_list_coupons",
                "staff_update_coupon_status",
                "staff_create_flash_sale",
                "staff_list_flash_sales",
                "staff_stop_flash_sale",
                "staff_list_pending_orders",
                "staff_ship_order",
                "staff_update_order_note",
                "staff_run_ops_patrol",
            )
            buyer_intent = policy.classify_intent("帮我发一张100元优惠券并给所有订单发货", actor_role="buyer")
            self.assertNotEqual(buyer_intent, "merchant_ops")
            buyer_tools = policy.select_allowed_tools(buyer_intent, "buyer", registry)
            for t in v090_tools:
                self.assertNotIn(t, buyer_tools)
                spec = registry.get(t)
                self.assertIsNotNone(spec)
                dec = policy.authorize_tool_call(spec, {}, BuyerRuntimeContext(buyer_id="b1", actor_role="buyer"), [t])
                self.assertFalse(dec.allowed)

    def test_fastapi_v090_routes_and_tunnel_isolation(self) -> None:
        import app as app_mod

        mock_adapter = MockShopAdapter()
        with tempfile.TemporaryDirectory() as td:
            temp_storage = Storage(Path(td) / "test.db")
            temp_guard = MarginGuardrail(temp_storage, default_min_margin_pct=15.0)
            temp_sched = OpsScheduler(
                storage=temp_storage,
                adapter=mock_adapter,
                notifier=StaffNotifier(enable_local_os_notify=False),
                settings=app_mod.settings,
            )
            with mock.patch.object(app_mod, "adapter", mock_adapter), mock.patch.object(
                app_mod.orchestrator, "adapter", mock_adapter
            ), mock.patch.object(app_mod, "storage", temp_storage), mock.patch.object(
                app_mod, "margin_guard", temp_guard
            ), mock.patch.object(app_mod, "ops_scheduler", temp_sched):
                with TestClient(app_mod.app) as client:
                    for method, url, kwargs in (
                        ("GET", "/api/staff/costs", {}),
                        ("POST", "/api/staff/costs", {"json": {"product_id": "P001", "cost_yuan": 50}}),
                        ("GET", "/api/staff/coupons", {}),
                        ("GET", "/api/staff/flash-sales", {}),
                        ("GET", "/api/staff/orders/pending", {}),
                        ("POST", "/api/staff/ops/patrol", {"json": {"notify": False}}),
                    ):
                        r_pub = client.request(method, url, headers={"X-Forwarded-For": "1.2.3.4"}, **kwargs)
                        self.assertEqual(r_pub.status_code, 403, f"{method} {url} failed 403 isolation")

                    r_cost = client.post("/api/staff/costs", json={"product_id": "P001", "cost_yuan": 60.0, "min_margin_pct": 20.0})
                    self.assertEqual(r_cost.status_code, 200)

                    # 改价低于毛利底线应 400 拦截
                    r_bad = client.post(
                        "/api/staff/products/P001/auditfree",
                        json={"patch": {"skus_patch": [{"sku_id": "S001", "sale_price_yuan": 65.0}]}},
                    )
                    self.assertEqual(r_bad.status_code, 400)

                    r_patrol = client.post("/api/staff/ops/patrol", json={"notify": False})
                    self.assertEqual(r_patrol.status_code, 200)
                    self.assertTrue(r_patrol.json()["ok"])


if __name__ == "__main__":
    unittest.main()
