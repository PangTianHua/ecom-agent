import asyncio
import base64
import struct
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.agent.permissions import PermissionPolicyEngine
from src.agent.state import BuyerRuntimeContext
from src.agent.tools import build_default_tool_registry
from src.channels.mock_shop import MockShopAdapter
from src.channels.wechat_shop import WeChatShopAdapter, _detect_image_meta
from src.orchestrator import SessionOrchestrator
from src.agent.graph import LangGraphEcomAgent
from src.rag import LocalKnowledgeRAG
from src.storage import Storage


def _fake_png_bytes(width: int = 1024, height: int = 1024) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"


class TestV070ProductOps(unittest.TestCase):
    def test_role_isolation_blocks_buyer_from_product_ops(self) -> None:
        adapter = MockShopAdapter()
        rag = LocalKnowledgeRAG(Path(tempfile.mkdtemp()) / "kb.json")
        registry = build_default_tool_registry(adapter, rag)
        policy = PermissionPolicyEngine()

        # 买家即使说出“把商品下架”，绝不能路由到 merchant_ops 或拿到任何上下架工具
        buyer_intent = policy.classify_intent("帮我把商品下架并新建一个商品", actor_role="buyer")
        self.assertNotEqual(buyer_intent, "merchant_ops")
        buyer_tools = policy.select_allowed_tools(buyer_intent, "buyer", registry)
        for forbidden in ("staff_list_product", "staff_delist_product", "staff_create_product", "staff_search_categories"):
            self.assertNotIn(forbidden, buyer_tools)

        # 即使伪造调用网关鉴权，buyer 也必须被拒绝
        buyer_ctx = BuyerRuntimeContext(buyer_id="buyer_001", actor_role="buyer")
        spec = registry.get("staff_delist_product")
        decision = policy.authorize_tool_call(spec, {"product_id": "P001"}, buyer_ctx, ["staff_delist_product"])
        self.assertFalse(decision.allowed)

        # 商家 staff 角色正常路由至 merchant_ops 并获得完整商品管理工具集
        staff_intent = policy.classify_intent("帮我把 P001 下架", actor_role="staff")
        self.assertEqual(staff_intent, "merchant_ops")
        staff_tools = policy.select_allowed_tools(staff_intent, "staff", registry)
        for expected in (
            "staff_list_products",
            "staff_list_product",
            "staff_delist_product",
            "staff_search_categories",
            "staff_get_category_rule",
            "staff_create_product",
        ):
            self.assertIn(expected, staff_tools)

    def test_mock_adapter_create_delist_list_lifecycle(self) -> None:
        async def _run() -> None:
            adapter = MockShopAdapter()
            imgs = []
            for idx in range(3):
                up = await adapter.upload_product_image(_fake_png_bytes(800 + idx, 800), filename=f"img_{idx}.png")
                self.assertTrue(up["ok"])
                imgs.append(up["img_url"])

            # 少于 3 张主图应拒绝
            bad = await adapter.create_product(
                {"title": "测试线", "head_imgs": imgs[:2], "skus": [{"sale_price": 3990, "stock_num": 10}]}
            )
            self.assertFalse(bad["ok"])

            # 满 3 张主图正常创建并上架
            created = await adapter.create_product(
                {
                    "title": "240W 智能数显快充数据线",
                    "cats": [{"cat_id": "1961"}],
                    "head_imgs": imgs,
                    "skus": [{"sale_price": 3990, "stock_num": 50, "sku_attrs": [{"attr_key": "规格", "attr_value": "1.5米"}]}],
                    "listing": 1,
                }
            )
            self.assertTrue(created["ok"])
            pid = created["product_id"]

            # 上架状态在售可见
            online_ids = [p["product_id"] for p in await adapter.list_products(status=5)]
            self.assertIn(pid, online_ids)

            # 下架后在售列表不可见，但全状态列表仍可见为自主下架
            dl = await adapter.delist_product(pid)
            self.assertTrue(dl["ok"])
            self.assertEqual(dl["status"], 11)
            self.assertNotIn(pid, [p["product_id"] for p in await adapter.list_products(status=5)])
            all_map = {p["product_id"]: p for p in await adapter.list_products(status=None)}
            self.assertEqual(all_map[pid]["status"], 11)

            # 重新上架成功
            ls = await adapter.list_product(pid)
            self.assertTrue(ls["ok"])
            self.assertEqual(ls["status"], 5)
            self.assertIn(pid, [p["product_id"] for p in await adapter.list_products(status=5)])

        asyncio.run(_run())

    def test_image_meta_and_wechat_error_translation(self) -> None:
        w, h, mime = _detect_image_meta(_fake_png_bytes(1024, 768), "hero.png")
        self.assertEqual((w, h, mime), (1024, 768, "image/png"))
        self.assertIn("保证金", WeChatShopAdapter._explain_product_error(10020070, "deposit"))
        self.assertIn("权限", WeChatShopAdapter._explain_product_error(48001, "api unauthorized"))

    def test_orchestrator_staged_images_and_reset(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                storage = Storage(root / "test.db")
                adapter = MockShopAdapter()
                rag = LocalKnowledgeRAG(root / "kb.json")
                agent = LangGraphEcomAgent(adapter, rag=rag)
                orch = SessionOrchestrator(storage=storage, adapter=adapter, agent=agent, debounce_seconds=0.0)

                for i in range(3):
                    up = await orch.upload_staff_product_image(_fake_png_bytes(800 + i, 800), filename=f"p{i}.png", staff_id="ou_test")
                    self.assertTrue(up["ok"])
                self.assertEqual(len(orch.get_staff_staged_images("ou_test")), 3)

                rst = orch.reset_staff_ops("ou_test", clear_images=True)
                self.assertTrue(rst["ok"])
                self.assertEqual(rst["cleared_images"], 3)
                self.assertEqual(orch.get_staff_staged_images("ou_test"), [])

        asyncio.run(_run())

    def test_fastapi_product_endpoints_and_tunnel_isolation(self) -> None:
        from unittest import mock
        import app as app_mod

        mock_adapter = MockShopAdapter()
        with mock.patch.object(app_mod, "adapter", mock_adapter), mock.patch.object(
            app_mod.orchestrator, "adapter", mock_adapter
        ):
            with TestClient(app_mod.app) as client:
                # 公网隧道请求（携带 X-Forwarded-For）必须返回 403
                r_pub = client.get("/api/staff/products", headers={"X-Forwarded-For": "1.2.3.4"})
                self.assertEqual(r_pub.status_code, 403)
                r_pub_chat = client.post(
                    "/api/staff/assistant/chat",
                    json={"text": "查商品"},
                    headers={"X-Forwarded-For": "1.2.3.4"},
                )
                self.assertEqual(r_pub_chat.status_code, 403)

                # 本机管理台可正常查询商品、上下架、上传图床图片并清空
                r_list = client.get("/api/staff/products?status=all")
                self.assertEqual(r_list.status_code, 200)
                self.assertEqual(r_list.json()["status"], "ok")

                r_dl = client.post("/api/staff/products/P001/delisting")
                self.assertEqual(r_dl.status_code, 200)
                self.assertEqual(r_dl.json()["status"], 11)

                r_ls = client.post("/api/staff/products/P001/listing")
                self.assertEqual(r_ls.status_code, 200)
                self.assertEqual(r_ls.json()["status"], 5)

                b64 = base64.b64encode(_fake_png_bytes(900, 900)).decode("ascii")
                r_up = client.post(
                    "/api/staff/products/upload-image",
                    json={"filename": "t.png", "data_base64": f"data:image/png;base64,{b64}", "staff_id": "unit_test"},
                )
                self.assertEqual(r_up.status_code, 200)
                self.assertTrue(r_up.json()["ok"])

                r_clr = client.delete("/api/staff/products/staged-images?staff_id=unit_test")
                self.assertEqual(r_clr.status_code, 200)
                self.assertGreaterEqual(r_clr.json()["cleared"], 1)


if __name__ == "__main__":
    unittest.main()
