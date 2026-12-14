import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from src.agent.bi_brain import build_daily_ops_brief, diagnose_store_health
from src.agent.bi_sql import BiSqlSandboxError, ReadOnlyBiSqlSandbox
from src.agent.permissions import PermissionPolicyEngine
from src.agent.state import BuyerRuntimeContext
from src.agent.tools import build_default_tool_registry
from src.channels.mock_shop import MockShopAdapter
from src.channels.wechat_shop import WeChatShopAdapter
from src.notifier import StaffNotifier
from src.ops_scheduler import OpsScheduler
from src.rag import LocalKnowledgeRAG
from src.storage import Storage


class TestV100BiBrain(unittest.TestCase):
    def test_wechat_compass_string_fen_and_funds_normalization(self) -> None:
        async def _run() -> None:
            adapter = WeChatShopAdapter("app_id", "app_secret")

            async def _fake_post(path: str, payload: dict):
                if path == "/channels/ec/compass/shop/overall/get":
                    return {
                        "errcode": 0,
                        "errmsg": "ok",
                        "data": {
                            "pay_gmv": "42292",
                            "pay_uv": "5",
                            "pay_order_cnt": "6",
                            "pay_refund_gmv": "2100",
                            "live_pay_gmv": "10000",
                            "feed_pay_gmv": "5000",
                            "product_click_uv": "100",
                        },
                    }
                if path == "/channels/ec/funds/getbalance":
                    return {
                        "errcode": 0,
                        "errmsg": "ok",
                        "available_amount": 45331,
                        "pending_amount": 7549,
                        "sub_mchid": "1588759201",
                    }
                return {"errcode": 0}

            with mock.patch.object(adapter, "_post_api_raw", side_effect=_fake_post):
                ov = await adapter.get_compass_shop_overall("20261213")
                self.assertTrue(ov["ok"])
                self.assertEqual(ov["pay_gmv_yuan"], 422.92)
                self.assertEqual(ov["pay_refund_gmv_yuan"], 21.0)
                self.assertEqual(ov["conversion_rate_pct"], 5.0)

                bal = await adapter.get_funds_balance()
                self.assertTrue(bal["ok"])
                self.assertEqual(bal["available_yuan"], 453.31)
                self.assertEqual(bal["pending_yuan"], 75.49)

        asyncio.run(_run())

    def test_readonly_bi_sql_sandbox_blocks_mutations_and_redacts_pii(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            storage = Storage(Path(td) / "test.db")
            storage.add_message("buyer_001", "buyer", "我的手机号是 13812345678，住朝阳区XX小区1号楼201室")
            storage.upsert_sku_cost("P001", 60.0, min_margin_pct=20.0)

            # 1. 合法只读查询：自动补 LIMIT 且对返回结果做 PII 脱敏
            res = ReadOnlyBiSqlSandbox.execute(
                storage.db_path,
                "SELECT buyer_id, content FROM messages",
            )
            self.assertTrue(res["ok"])
            self.assertIn("LIMIT 50", res["sql"])
            self.assertEqual(res["row_count"], 1)
            self.assertNotIn("13812345678", res["rows"][0]["content"])
            self.assertIn("138****5678", res["rows"][0]["content"])

            # 2. 拦截一切写操作、注释绕过、多语句与系统表
            for bad_sql in (
                "DELETE FROM messages",
                "DROP TABLE sessions",
                "UPDATE sku_costs SET cost_yuan = 0",
                "INSERT INTO sku_costs VALUES ('P1','',1,1,'', '')",
                "PRAGMA table_info(sessions)",
                "SELECT * FROM kv_settings",
                "SELECT * FROM sessions; DROP TABLE sessions",
                "SELECT * FROM sessions -- comment",
            ):
                with self.assertRaises(BiSqlSandboxError, msg=f"Should reject: {bad_sql}"):
                    ReadOnlyBiSqlSandbox.execute(storage.db_path, bad_sql)

    def test_daily_brief_and_store_diagnosis(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                storage = Storage(Path(td) / "test.db")
                adapter = MockShopAdapter()
                # 给 P001 设置高于 89 元成本的成本价 -> 触发毛利风险诊断
                storage.upsert_sku_cost("P001", 80.0, min_margin_pct=20.0)

                brief = await build_daily_ops_brief(storage, adapter, ds="20261213")
                self.assertTrue(brief["ok"])
                self.assertIn("店铺成交", brief["brief_markdown"])
                self.assertIn("资金账户", brief["brief_markdown"])
                self.assertIn("智能客服", brief["brief_markdown"])

                # 模拟高退款与低转化罗盘数据验证诊断引擎
                async def _fake_compass_list(ds: str = "", *, limit: int = 15, offset: int = 0):
                    return {
                        "ok": True,
                        "ds": ds or "20261213",
                        "products": [
                            {
                                "product_id": "P002",
                                "title": "UPF50+ 冰丝防晒外套",
                                "pay_refund_ratio_pct": 22.5,
                                "product_click_uv": 120,
                                "conversion_rate_pct": 0.5,
                            }
                        ],
                    }

                with mock.patch.object(adapter, "get_compass_product_list", side_effect=_fake_compass_list):
                    diag = await diagnose_store_health(storage, adapter, ds="20261213")
                    self.assertTrue(diag["ok"])
                    types = {f["type"] for f in diag["findings"]}
                    self.assertIn("high_refund", types)
                    self.assertIn("low_conversion", types)
                    self.assertIn("margin_risk", types)
                    self.assertIn("low_stock", types)

        asyncio.run(_run())

    def test_rbac_blocks_buyer_from_all_v100_bi_tools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            storage = Storage(root / "test.db")
            adapter = MockShopAdapter()
            rag = LocalKnowledgeRAG(root / "kb.json")
            registry = build_default_tool_registry(adapter, rag, storage=storage)
            policy = PermissionPolicyEngine()

            v100_tools = (
                "staff_get_daily_ops_brief",
                "staff_get_compass_metrics",
                "staff_get_funds_summary",
                "staff_diagnose_store_health",
                "staff_query_bi_sql",
            )
            buyer_intent = policy.classify_intent("查一下店铺账户余额和罗盘成交额", actor_role="buyer")
            self.assertNotEqual(buyer_intent, "merchant_ops")
            buyer_tools = policy.select_allowed_tools(buyer_intent, "buyer", registry)
            for t in v100_tools:
                self.assertNotIn(t, buyer_tools)
                spec = registry.get(t)
                self.assertIsNotNone(spec)
                dec = policy.authorize_tool_call(spec, {}, BuyerRuntimeContext(buyer_id="b1", actor_role="buyer"), [t])
                self.assertFalse(dec.allowed)

    def test_fastapi_v100_routes_and_tunnel_isolation(self) -> None:
        import app as app_mod

        mock_adapter = MockShopAdapter()
        with tempfile.TemporaryDirectory() as td:
            temp_storage = Storage(Path(td) / "test.db")
            temp_sched = OpsScheduler(
                storage=temp_storage,
                adapter=mock_adapter,
                notifier=StaffNotifier(enable_local_os_notify=False),
                settings=app_mod.settings,
            )
            with mock.patch.object(app_mod, "adapter", mock_adapter), mock.patch.object(
                app_mod.orchestrator, "adapter", mock_adapter
            ), mock.patch.object(app_mod, "storage", temp_storage), mock.patch.object(
                app_mod, "ops_scheduler", temp_sched
            ):
                with TestClient(app_mod.app) as client:
                    h = client.get("/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertTrue(str(h.json()["version"]).startswith("1.0."))

                    for method, url, kwargs in (
                        ("GET", "/api/staff/bi/brief", {}),
                        ("GET", "/api/staff/bi/compass", {}),
                        ("GET", "/api/staff/bi/funds", {}),
                        ("GET", "/api/staff/bi/diagnosis", {}),
                        ("POST", "/api/staff/bi/sql", {"json": {"sql": "SELECT COUNT(*) AS cnt FROM sessions"}}),
                    ):
                        r_pub = client.request(method, url, headers={"X-Forwarded-For": "8.8.8.8"}, **kwargs)
                        self.assertEqual(r_pub.status_code, 403, f"{method} {url} failed 403 isolation")

                    self.assertEqual(client.get("/api/staff/bi/brief").status_code, 200)
                    self.assertEqual(client.get("/api/staff/bi/compass").status_code, 200)
                    self.assertEqual(client.get("/api/staff/bi/funds").status_code, 200)
                    self.assertEqual(client.get("/api/staff/bi/diagnosis").status_code, 200)
                    r_sql = client.post("/api/staff/bi/sql", json={"sql": "SELECT COUNT(*) AS cnt FROM sessions"})
                    self.assertEqual(r_sql.status_code, 200)
                    self.assertTrue(r_sql.json()["ok"])

                    r_bad_sql = client.post("/api/staff/bi/sql", json={"sql": "DELETE FROM sessions"})
                    self.assertEqual(r_bad_sql.status_code, 400)


if __name__ == "__main__":
    unittest.main()
