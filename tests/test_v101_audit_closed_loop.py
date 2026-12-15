import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import app as app_mod
from src.agent.audit_diagnoser import build_product_audit_diagnosis
from src.agent.compliance import ProductComplianceChecker
from src.agent.tools import build_default_tool_registry
from src.agent.state import BuyerRuntimeContext
from src.channels.mock_shop import MockShopAdapter
from src.notifier import StaffNotifier
from src.ops_scheduler import OpsScheduler
from src.orchestrator import SessionOrchestrator, parse_wechat_audit_info
from src.rag import LocalKnowledgeRAG
from src.storage import Storage


class _DummyAgent:
    def __init__(self, rag: LocalKnowledgeRAG) -> None:
        self.rag = rag


class TestV101AuditClosedLoop(unittest.TestCase):
    def test_no_circular_import_from_src_storage(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", "import src.storage; print('OK')"],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OK", proc.stdout)

    def test_parse_wechat_audit_info_and_persist_remediate(self) -> None:
        raw_audit_info = json.dumps(
            {
                "busi_audit_info": {
                    "item_list": [
                        {
                            "busi_show_field_api": "title",
                            "multi_failed_reasons": [
                                {"audit_reason": "无品牌商品标题不得包含未授权第三方商标 Qi2 / 苹果"},
                                {"audit_reason": "需补充充电头 3C 强制认证证书"},
                            ],
                            "applicable_strategy_flag_list": [2],
                        }
                    ]
                },
                "user_strategy_flag_list": [],
            },
            ensure_ascii=False,
        )
        failed_items, parsed = parse_wechat_audit_info(raw_audit_info)
        self.assertEqual(len(failed_items), 1)
        self.assertEqual(failed_items[0]["field"], "title")
        self.assertEqual(len(failed_items[0]["reasons"]), 2)
        self.assertIn("busi_audit_info", parsed)

        with tempfile.TemporaryDirectory() as td:
            storage = Storage(Path(td) / "test.db")
            adapter = MockShopAdapter()
            rag = LocalKnowledgeRAG(Path(td) / "kb.json", embedding_provider=None)
            notifier = StaffNotifier(enable_local_os_notify=False)
            orch = SessionOrchestrator(storage=storage, adapter=adapter, agent=_DummyAgent(rag), notifier=notifier)

            res = asyncio.run(
                orch.handle_wechat_ops_event(
                    "product_spu_audit",
                    {
                        "CreateTime": 1765000001,
                        "ProductSpuAudit": {
                            "product_id": "P001",
                            "status": 2,
                            "reason": "",
                            "audit_info": raw_audit_info,
                        },
                    },
                )
            )
            self.assertTrue(res["handled"])
            records = storage.list_product_audit_records("P001", limit=10)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["status"], 2)
            self.assertFalse(records[0]["remediated"])
            self.assertIn("Qi2", records[0]["reason"])
            self.assertIn("3C", records[0]["reason"])
            self.assertEqual(records[0]["failed_items"][0]["field"], "title")

            # detail 工具应透出 audit_history 与 latest_reject_reason
            reg = build_default_tool_registry(adapter, rag=rag, storage=storage)
            ctx = BuyerRuntimeContext(buyer_id="staff_1", channel="feishu", actor_role="admin")
            det = asyncio.run(reg.get("staff_get_product_detail").handler({"product_id": "P001"}, ctx))
            self.assertIn("Qi2", det["latest_reject_reason"])
            self.assertEqual(len(det["audit_history"]), 1)

            # 诊断工具应汇总真实回调原因
            diag = asyncio.run(reg.get("staff_diagnose_audit_failure").handler({"product_id": "P001"}, ctx))
            self.assertTrue(diag["ok"])
            self.assertTrue(any(c["source"] == "微信审核回调" for c in diag["suspected_causes"]))

            # 审核通过事件应标记 remediated=1
            res_ok = asyncio.run(
                orch.handle_wechat_ops_event(
                    "product_spu_audit",
                    {"CreateTime": 1765000002, "ProductSpuAudit": {"product_id": "P001", "status": 3}},
                )
            )
            self.assertTrue(res_ok["handled"])
            records_after = storage.list_product_audit_records("P001", limit=10)
            self.assertTrue(all(r["remediated"] for r in records_after))

    def test_compliance_unbranded_trademark_and_3c_bundle_warnings(self) -> None:
        report = ProductComplianceChecker.check_product(
            title="Qi2 15W磁吸三合一折叠无线充电支架 适配苹果16手表",
            short_title="Qi2磁吸无线充",
            desc_text="支持 MagSafe 磁吸快充，套装含 35W 氮化镓充电头。",
            attrs={"功能": "MagSafe磁吸"},
            skus=[{"spec_value": "折叠旗舰套装（含35W氮化镓头）", "sale_price_yuan": 199.0, "stock_num": 50}],
            brand_id="2100000000",
            cat_id="1962",
        )
        self.assertTrue(report.ok)
        self.assertFalse(report.blocked)
        rules = {i.rule for i in report.issues}
        self.assertIn("无品牌商品疑似含未授权商标/品牌词", rules)
        self.assertIn("疑似搭售3C强制认证充电头", rules)

    def test_ops_scheduler_patrol_detects_audit_failed_products(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            storage = Storage(Path(td) / "test.db")
            adapter = MockShopAdapter()
            adapter._products["P_FAIL"] = {
                "product_id": "P_FAIL",
                "name": "测试审核失败无线充",
                "status": 0,
                "sale_status": "草稿/待审核",
                "edit_status": 3,
                "price": 149.0,
                "price_yuan": 149.0,
                "stock": {"S1": 20},
                "total_stock": 20,
                "skus": [],
            }
            storage.add_product_audit_record(
                product_id="P_FAIL",
                event_type="product_spu_audit",
                status=2,
                reason="标题含未授权品牌词",
            )
            sched = OpsScheduler(
                storage=storage,
                adapter=adapter,
                notifier=StaffNotifier(enable_local_os_notify=False),
                settings=app_mod.settings,
            )
            res = asyncio.run(sched.run_ops_patrol(notify=False))
            self.assertEqual(res["audit_failed_count"], 1)
            self.assertEqual(res["audit_failed_products"][0]["product_id"], "P_FAIL")
            self.assertIn("未授权品牌词", res["audit_failed_products"][0]["latest_reason"])

    def test_audit_diagnosis_and_note_api_and_mock_methods(self) -> None:
        adapter = MockShopAdapter()
        self.assertTrue(asyncio.run(adapter.get_product_restricted_info(["P001"]))["ok"])
        self.assertFalse(asyncio.run(adapter.check_product_category_match("测试", [], "cat1"))["wrong_cat"])
        self.assertTrue(asyncio.run(adapter.category_precheck("cat1"))["all_pass"])

        with tempfile.TemporaryDirectory() as td:
            temp_storage = Storage(Path(td) / "api.db")
            adapter._products["P_DIAG"] = {
                "product_id": "P_DIAG",
                "name": "Qi2 无线充含充电头",
                "title": "Qi2 无线充含充电头",
                "status": 0,
                "sale_status": "草稿",
                "edit_status": 3,
                "brand_id": "2100000000",
                "head_imgs": ["https://example.com/1.jpg"],
                "desc_info": {"desc": "含35W氮化镓充电头"},
                "skus": [],
                "stock": {},
            }
            temp_sched = OpsScheduler(
                storage=temp_storage,
                adapter=adapter,
                notifier=StaffNotifier(enable_local_os_notify=False),
                settings=app_mod.settings,
            )
            with mock.patch.object(app_mod, "adapter", adapter), mock.patch.object(
                app_mod.orchestrator, "adapter", adapter
            ), mock.patch.object(app_mod, "storage", temp_storage), mock.patch.object(
                app_mod, "ops_scheduler", temp_sched
            ):
                with TestClient(app_mod.app) as client:
                    h = client.get("/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertTrue(str(h.json()["version"]).startswith("1.0."))

                    # 公网 IP 隔离 403
                    r_pub = client.get("/api/staff/products/P_DIAG/audit-diagnosis", headers={"X-Forwarded-For": "8.8.8.8"})
                    self.assertEqual(r_pub.status_code, 403)

                    r_diag = client.get("/api/staff/products/P_DIAG/audit-diagnosis")
                    self.assertEqual(r_diag.status_code, 200)
                    d = r_diag.json()
                    self.assertTrue(d["ok"])
                    self.assertTrue(d["webhook_health"]["webhook_warning"])
                    self.assertGreaterEqual(len(d["suspected_causes"]), 2)

                    r_note = client.post(
                        "/api/staff/products/P_DIAG/audit-note",
                        json={"reason": "人工录入：请去掉 Qi2 字样并删除充电头", "field": "title"},
                    )
                    self.assertEqual(r_note.status_code, 200)
                    self.assertEqual(r_note.json()["diagnosis"]["audit_history"][0]["event_type"], "manual_note")


if __name__ == "__main__":
    unittest.main()
