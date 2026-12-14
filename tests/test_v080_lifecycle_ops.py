import asyncio
import dataclasses
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from src.agent.compliance import ProductComplianceChecker
from src.agent.graph import LangGraphEcomAgent
from src.agent.permissions import PermissionPolicyEngine
from src.agent.product_kb_sync import product_kb_doc_id
from src.agent.state import BuyerRuntimeContext
from src.agent.tools import build_default_tool_registry
from src.channels.mock_shop import MockShopAdapter
from src.config import settings as global_settings
from src.notifier import StaffNotifier
from src.orchestrator import SessionOrchestrator
from src.rag import LocalKnowledgeRAG
from src.storage import Storage


def _fake_png_bytes(width: int = 900, height: int = 900) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"


class TestV080LifecycleOps(unittest.TestCase):
    def test_compliance_checker_blocks_and_allows_clean_copy(self) -> None:
        # 1. 正常含百分比材质描述（100%纯棉）不得误杀
        clean = ProductComplianceChecker.check_product(
            title="100%纯棉重磅短袖T恤 280g 舒适透气",
            short_title="纯棉短袖T恤",
            desc_text="精选新疆长绒棉，日常通勤百搭，支持 7 天无理由退换。",
            attrs={"材质": "100%纯棉", "产地": "中国大陆"},
            skus=[{"sale_price_yuan": 89.0, "stock_num": 50}],
            require_title=True,
        )
        self.assertTrue(clean.ok)
        self.assertFalse(clean.blocked)
        self.assertEqual(clean.issues, [])

        # 2. 拦截站外引流、医疗功效与广告法极限词
        bad = ProductComplianceChecker.check_product(
            title="全网最低价包治百病神效护膝",
            desc_text="加微信看实拍图，好评返现 5 元，100%有效根治老寒腿。",
            attrs={"卖点": "国家级第一品牌"},
            skus=[{"sale_price_yuan": 99.0, "stock_num": 10}],
            require_title=True,
        )
        self.assertFalse(bad.ok)
        self.assertTrue(bad.blocked)
        rules = {i.rule for i in bad.issues if i.severity == "BLOCK"}
        self.assertIn("站外引流/私下交易违禁词", rules)
        self.assertIn("医疗疗效/虚假功效宣称", rules)
        self.assertIn("广告法绝对化极限词", rules)

        # 3. 软性词仅给 WARN 不拦截
        warn_only = ProductComplianceChecker.check_product(
            title="年度天花板级静音蓝牙耳机",
            desc_text="佩戴舒适，音质清晰。",
            require_title=True,
        )
        self.assertTrue(warn_only.ok)
        self.assertFalse(warn_only.blocked)
        self.assertTrue(any(i.severity == "WARN" for i in warn_only.issues))

    def test_graph_max_tokens_and_sandbox_per_tool_limit(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                adapter = MockShopAdapter()
                rag = LocalKnowledgeRAG(root / "kb.json")
                s = dataclasses.replace(
                    global_settings,
                    llm_api_key="test-key",
                    llm_base_url="https://api.example.com/v1",
                    llm_model="MiniMax-M3",
                    data_dir=root,
                )
                agent = LangGraphEcomAgent(adapter, settings=s, rag=rag)
                self.assertEqual(getattr(agent._chat_model, "max_tokens", None), 4096)

                # 买家工具仍保持默认 500 字符裁剪
                buyer_ctx = BuyerRuntimeContext(buyer_id="buyer_001", actor_role="buyer")
                seen_buyer_args: dict[str, str] = {}

                async def _echo_buyer(args, _ctx):
                    seen_buyer_args.update(args)
                    return {"len": len(args.get("q", ""))}

                res_b = await agent.sandbox.execute(
                    tool_name="search_shop_policy",
                    domain="policy",
                    permission_level=agent.registry.get("search_shop_policy").permission,
                    fn=_echo_buyer,
                    args={"q": "A" * 800},
                    ctx=buyer_ctx,
                )
                self.assertTrue(res_b.ok)
                self.assertEqual(len(seen_buyer_args["q"]), 500)

                # 商家 staff_create_product 使用 spec.max_arg_str_len=6000，不被 500 字符截断
                imgs = [(await adapter.upload_product_image(_fake_png_bytes(800 + i, 800)))["img_url"] for i in range(3)]
                staff_ctx = BuyerRuntimeContext(buyer_id="staff_ops:admin", actor_role="staff", staged_images=tuple(imgs))
                spec = agent.registry.get("staff_create_product")
                self.assertEqual(spec.max_arg_str_len, 6000)
                long_attrs = json.dumps({f"参数{i}": f"说明内容_{'X' * 30}_{i}" for i in range(25)}, ensure_ascii=False)
                self.assertGreater(len(long_attrs), 1000)
                long_desc = "卖点详情：" + ("超长合规商品图文描述。" * 80)
                self.assertGreater(len(long_desc), 600)

                res_s = await agent.sandbox.execute(
                    tool_name=spec.name,
                    domain=spec.domain.value,
                    permission_level=spec.permission,
                    fn=spec.handler,
                    args={
                        "title": "长参数测试快充数据线",
                        "cat_id": "1961",
                        "skus_json": json.dumps([{"spec_value": "2米", "sale_price_yuan": 49.9, "stock_num": 30}]),
                        "attrs_json": long_attrs,
                        "desc_text": long_desc,
                    },
                    ctx=staff_ctx,
                    timeout_s=spec.timeout_s,
                    max_arg_str_len=spec.max_arg_str_len,
                )
                self.assertTrue(res_s.ok)
                self.assertTrue(res_s.data.get("ok"), res_s.data)

        asyncio.run(_run())

    def test_mock_full_lifecycle_and_rag_auto_sync(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                adapter = MockShopAdapter()
                rag = LocalKnowledgeRAG(root / "kb.json")
                registry = build_default_tool_registry(adapter, rag)
                imgs = [(await adapter.upload_product_image(_fake_png_bytes(810 + i, 810)))["img_url"] for i in range(3)]
                staff_ctx = BuyerRuntimeContext(buyer_id="staff_ops:admin", actor_role="staff", staged_images=tuple(imgs))

                # 1. 合规拦截：违规标题不能创建商品
                blocked = await registry.get("staff_create_product").handler(
                    {
                        "title": "全网最低价超级数据线",
                        "cat_id": "1961",
                        "skus_json": json.dumps([{"spec_value": "1米", "sale_price_yuan": 29.0, "stock_num": 10}]),
                    },
                    staff_ctx,
                )
                self.assertFalse(blocked["ok"])
                self.assertTrue(blocked.get("compliance_blocked"))

                # 2. 正常创建并上架 -> 自动写入 RAG
                created = await registry.get("staff_create_product").handler(
                    {
                        "title": "240W 氮化镓快充数据线",
                        "cat_id": "1961",
                        "skus_json": json.dumps(
                            [
                                {"spec_value": "1.5米 黑", "sale_price_yuan": 39.9, "stock_num": 40},
                                {"spec_value": "2.0米 白", "sale_price_yuan": 49.9, "stock_num": 25},
                            ]
                        ),
                        "attrs_json": json.dumps({"产地": "中国大陆", "材质": "编织线"}),
                        "express_template_id": "CUSTOM_TPL_88",
                        "after_sale_address_id": "CUSTOM_ADDR_99",
                    },
                    staff_ctx,
                )
                self.assertTrue(created["ok"])
                pid = created["product_id"]
                doc_ids = {d["id"] for d in rag.load_docs()}
                self.assertIn(product_kb_doc_id(pid), doc_ids)

                # 3. 免审更新单个 SKU 价格与库存
                detail = await adapter.get_product_detail(pid, data_type=3)
                first_sku_id = detail["skus"][0]["sku_id"]
                af_res = await registry.get("staff_auditfree_update_product").handler(
                    {
                        "product_id": pid,
                        "skus_patch_json": json.dumps([{"sku_id": first_sku_id, "sale_price_yuan": 35.0, "stock_num": 60}]),
                    },
                    staff_ctx,
                )
                self.assertTrue(af_res["ok"])
                after_af = await adapter.get_product_detail(pid, data_type=3)
                self.assertEqual(after_af["skus"][0]["price"], 35.0)
                self.assertEqual(after_af["skus"][0]["stock_num"], 60)

                # 4. 全量深合并改标题+部分属性：保留未修改 SKU 与已有属性
                upd_res = await registry.get("staff_update_product").handler(
                    {
                        "product_id": pid,
                        "title": "240W 氮化镓快充数据线 升级款",
                        "attrs_json": json.dumps({"保修期": "2年"}),
                    },
                    staff_ctx,
                )
                self.assertTrue(upd_res["ok"])
                after_upd = await adapter.get_product_detail(pid, data_type=3)
                self.assertEqual(after_upd["name"], "240W 氮化镓快充数据线 升级款")
                self.assertEqual(len(after_upd["skus"]), 2)
                self.assertEqual(after_upd["attrs"]["产地"], "中国大陆")
                self.assertEqual(after_upd["attrs"]["保修期"], "2年")

                # 5. 快速改库存（add/sub/set）+ 查库存流水
                s_add = await registry.get("staff_update_stock").handler(
                    {"product_id": pid, "sku_id": first_sku_id, "mode": "add", "num": 15}, staff_ctx
                )
                self.assertTrue(s_add["ok"])
                self.assertEqual(s_add["ending_stock"], 75)

                s_sub = await registry.get("staff_update_stock").handler(
                    {"product_id": pid, "sku_id": first_sku_id, "mode": "sub", "num": 5}, staff_ctx
                )
                self.assertTrue(s_sub["ok"])
                self.assertEqual(s_sub["ending_stock"], 70)

                flow_res = await registry.get("staff_get_stock_flow").handler(
                    {"product_id": pid, "sku_id": first_sku_id, "days": 7}, staff_ctx
                )
                self.assertTrue(flow_res["ok"])
                self.assertEqual(flow_res["count"], 2)
                self.assertEqual(flow_res["flows"][0]["op_text"], "减少库存")

                # 6. 撤回审核（edit_status=2 -> 1）
                adapter._products[pid]["edit_status"] = 2
                adapter._products[pid]["edit_status_text"] = "审核中"
                cancel_res = await registry.get("staff_cancel_product_audit").handler({"product_id": pid}, staff_ctx)
                self.assertTrue(cancel_res["ok"])
                self.assertEqual(adapter._products[pid]["edit_status"], 1)

                # 7. 下架与删除均从 RAG 清理
                delist_res = await registry.get("staff_delist_product").handler({"product_id": pid}, staff_ctx)
                self.assertTrue(delist_res["ok"])
                self.assertNotIn(product_kb_doc_id(pid), {d["id"] for d in rag.load_docs()})

                no_confirm = await registry.get("staff_delete_product").handler({"product_id": pid, "confirm_delete": False}, staff_ctx)
                self.assertFalse(no_confirm["ok"])

                del_res = await registry.get("staff_delete_product").handler({"product_id": pid, "confirm_delete": True}, staff_ctx)
                self.assertTrue(del_res["ok"])
                self.assertNotIn(pid, adapter._products)

        asyncio.run(_run())

    def test_rbac_blocks_buyer_from_all_new_staff_tools(self) -> None:
        adapter = MockShopAdapter()
        rag = LocalKnowledgeRAG(Path(tempfile.mkdtemp()) / "kb.json")
        registry = build_default_tool_registry(adapter, rag)
        policy = PermissionPolicyEngine()

        new_staff_tools = (
            "staff_check_product_compliance",
            "staff_update_product",
            "staff_auditfree_update_product",
            "staff_cancel_product_audit",
            "staff_delete_product",
            "staff_update_stock",
            "staff_get_stock_flow",
        )
        buyer_intent = policy.classify_intent("帮我把商品库存改成0并且删除商品", actor_role="buyer")
        self.assertNotEqual(buyer_intent, "merchant_ops")
        buyer_tools = policy.select_allowed_tools(buyer_intent, "buyer", registry)
        for tool_name in new_staff_tools:
            self.assertNotIn(tool_name, buyer_tools)
            spec = registry.get(tool_name)
            self.assertIsNotNone(spec)
            decision = policy.authorize_tool_call(spec, {"product_id": "P001"}, BuyerRuntimeContext(buyer_id="b1", actor_role="buyer"), [tool_name])
            self.assertFalse(decision.allowed)

    def test_proactive_wechat_ops_events_and_dedup(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                storage = Storage(root / "test.db")
                adapter = MockShopAdapter()
                rag = LocalKnowledgeRAG(root / "kb.json")
                agent = LangGraphEcomAgent(adapter, rag=rag)
                notifier = StaffNotifier(enable_local_os_notify=False)
                orch = SessionOrchestrator(storage=storage, adapter=adapter, agent=agent, notifier=notifier, debounce_seconds=0.0)

                calls: list[dict[str, str]] = []

                async def _fake_notify(*, kind="ops_info", title="", body="", extra=None):
                    calls.append({"kind": kind, "title": title, "body": body})

                with mock.patch.object(notifier, "notify_ops_event", side_effect=_fake_notify):
                    # 1. 审核通过 -> 同步 RAG + ops_ok
                    r1 = await orch.handle_wechat_ops_event(
                        "product_spu_audit",
                        {"CreateTime": 1700000001, "ProductSpuAudit": {"product_id": "P001", "status": 3}},
                    )
                    self.assertTrue(r1["handled"])
                    self.assertIn(product_kb_doc_id("P001"), {d["id"] for d in rag.load_docs()})
                    self.assertEqual(calls[-1]["kind"], "ops_ok")

                    # 相同事件重放去重
                    r1_dup = await orch.handle_wechat_ops_event(
                        "product_spu_audit",
                        {"CreateTime": 1700000001, "ProductSpuAudit": {"product_id": "P001", "status": 3}},
                    )
                    self.assertTrue(r1_dup.get("duplicate"))
                    self.assertEqual(len(calls), 1)

                    # 2. 审核驳回 -> ops_alert + 整改建议
                    await orch.handle_wechat_ops_event(
                        "product_spu_audit",
                        {"CreateTime": 1700000002, "ProductSpuAudit": {"product_id": "P002", "status": 2, "reason": "标题存在极限词"}},
                    )
                    self.assertEqual(calls[-1]["kind"], "ops_alert")
                    self.assertIn("整改建议", calls[-1]["body"])

                    # 3. 平台异常下架 -> 从 RAG 移出 + ops_alert
                    await orch.handle_wechat_ops_event(
                        "product_spu_listing",
                        {"CreateTime": 1700000003, "ProductSpuListing": {"product_id": "P001", "status": 13, "reason": "类目违规"}},
                    )
                    self.assertEqual(calls[-1]["kind"], "ops_alert")
                    self.assertNotIn(product_kb_doc_id("P001"), {d["id"] for d in rag.load_docs()})

                    # 4. 纠纷更新（finder_shop_complaint）
                    await orch.handle_wechat_ops_event(
                        "channels_ec_complaint_update",
                        {
                            "CreateTime": 1700000004,
                            "finder_shop_complaint": {
                                "complaint_id": "CMP_001",
                                "complaint_status": 100,
                                "order_id": "ORD_001",
                                "after_sale_order_id": "AS_001",
                            },
                        },
                    )
                    self.assertEqual(calls[-1]["kind"], "ops_alert")
                    self.assertIn("CMP_001", calls[-1]["body"])

                    # 5. 售后状态更新（finder_shop_aftersale_status_update）
                    await orch.handle_wechat_ops_event(
                        "channels_ec_aftersale_update",
                        {
                            "CreateTime": 1700000005,
                            "finder_shop_aftersale_status_update": {
                                "after_sale_order_id": "AS_002",
                                "order_id": "ORD_002",
                                "status": "MERCHANT_PROCESSING",
                            },
                        },
                    )
                    self.assertEqual(calls[-1]["kind"], "ops_alert")
                    self.assertIn("AS_002", calls[-1]["body"])

        asyncio.run(_run())

    def test_fastapi_v080_routes_and_tunnel_isolation(self) -> None:
        import app as app_mod

        mock_adapter = MockShopAdapter()
        with tempfile.TemporaryDirectory() as td:
            temp_rag = LocalKnowledgeRAG(Path(td) / "kb.json")
            with mock.patch.object(app_mod, "adapter", mock_adapter), mock.patch.object(
                app_mod.orchestrator, "adapter", mock_adapter
            ), mock.patch.object(app_mod, "rag", temp_rag):
                with TestClient(app_mod.app) as client:
                    h = client.get("/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertTrue(bool(h.json().get("version")))

                    # 公网隧道（带 X-Forwarded-For）必须全部 403
                    for method, url, kwargs in (
                        ("POST", "/api/staff/products/compliance-check", {"json": {"title": "测试"}}),
                        ("POST", "/api/staff/products/P001/update", {"json": {"patch": {"title": "新标题"}}}),
                        ("POST", "/api/staff/products/P001/auditfree", {"json": {"patch": {"skus_patch": [{"sku_id": "S001", "stock_num": 10}]}}}),
                        ("POST", "/api/staff/products/P001/audit/cancel", {}),
                        ("DELETE", "/api/staff/products/P001", {}),
                        ("POST", "/api/staff/products/P001/stock", {"json": {"sku_id": "S001", "mode": "set", "num": 10}}),
                        ("GET", "/api/staff/products/P001/stock-flow?sku_id=S001", {}),
                    ):
                        r_pub = client.request(method, url, headers={"X-Forwarded-For": "8.8.8.8"}, **kwargs)
                        self.assertEqual(r_pub.status_code, 403, f"{method} {url} did not return 403")

                    # 本机管理台接口正常闭环
                    r_chk = client.post("/api/staff/products/compliance-check", json={"title": "全网最低价测试"})
                    self.assertEqual(r_chk.status_code, 200)
                    self.assertTrue(r_chk.json()["blocked"])

                    r_af = client.post(
                        "/api/staff/products/P001/auditfree",
                        json={"patch": {"skus_patch": [{"sku_id": "S001", "sale_price_yuan": 79.0, "stock_num": 30}]}},
                    )
                    self.assertEqual(r_af.status_code, 200)
                    self.assertTrue(r_af.json()["ok"])

                    r_upd = client.post(
                        "/api/staff/products/P001/update",
                        json={"patch": {"title": "重磅 280g 纯棉短袖 T 恤 2026新款"}, "listing": 1},
                    )
                    self.assertEqual(r_upd.status_code, 200)
                    self.assertTrue(r_upd.json()["ok"])

                    r_stk = client.post(
                        "/api/staff/products/P001/stock",
                        json={"sku_id": "S001", "mode": "add", "num": 5},
                    )
                    self.assertEqual(r_stk.status_code, 200)
                    self.assertEqual(r_stk.json()["ending_stock"], 35)

                    r_flow = client.get("/api/staff/products/P001/stock-flow?sku_id=S001")
                    self.assertEqual(r_flow.status_code, 200)
                    self.assertEqual(r_flow.json()["count"], 1)

                    r_del = client.delete("/api/staff/products/P002")
                    self.assertEqual(r_del.status_code, 200)
                    self.assertTrue(r_del.json()["ok"])


if __name__ == "__main__":
    unittest.main()
