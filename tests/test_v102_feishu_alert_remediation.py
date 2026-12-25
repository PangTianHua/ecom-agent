import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

import app as app_mod
from src.agent.permissions import PermissionLevel, PermissionPolicyEngine
from src.agent.sandbox import ToolSandbox
from src.agent.state import AgentResult, BuyerRuntimeContext
from src.agent.tools import build_default_tool_registry
from src.channels.mock_shop import MockShopAdapter
from src.feishu_bot import FeishuAppBot
from src.notifier import StaffNotifier
from src.ops_scheduler import OpsScheduler
from src.orchestrator import SessionOrchestrator
from src.rag import LocalKnowledgeRAG
from src.storage import Storage


class _CaptureAgent:
    def __init__(self, rag: LocalKnowledgeRAG) -> None:
        self.rag = rag
        self.captured_prompts: list[str] = []

    async def invoke_turn(self, *, thread_id: str, user_text: str, ctx: BuyerRuntimeContext) -> AgentResult:
        self.captured_prompts.append(user_text)
        return AgentResult(
            reply="ok",
            intent="merchant_ops",
            tool_calls=[],
            graph_trace=[],
            usage={},
            model="mock",
        )


class TestV102FeishuAlertRemediation(unittest.TestCase):
    def test_feishu_ops_alerts_storage_and_orchestrator_context_injection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            storage = Storage(Path(td) / "test.db")
            rec = storage.add_feishu_ops_alert(
                "om_alert_123",
                "ops_alert",
                "店铺履约、库存与商品审核巡检预警",
                "• 低库存：10002044243746\n• 审核失败：10002085113736",
                {"low_stock": 1, "audit_failed": 2},
            )
            self.assertEqual(rec["feishu_msg_id"], "om_alert_123")
            found = storage.get_feishu_ops_alert_by_msg_id("om_alert_123")
            self.assertIsNotNone(found)
            self.assertEqual(found["extra"]["audit_failed"], 2)
            recent = storage.list_recent_feishu_ops_alerts(limit=5, max_age_hours=24.0)
            self.assertEqual(len(recent), 1)

            adapter = MockShopAdapter()
            rag = LocalKnowledgeRAG(Path(td) / "kb.json", embedding_provider=None)
            agent = _CaptureAgent(rag)
            orch = SessionOrchestrator(
                storage=storage,
                adapter=adapter,
                agent=agent,
                notifier=StaffNotifier(enable_local_os_notify=False),
            )

            # 1) 未引用卡片但在飞书频道回复“去全部解决它们”，自动注入最近一条预警
            asyncio.run(orch.handle_staff_ops_message("去全部解决它们", staff_id="ou_admin1", channel="feishu"))
            self.assertIn("系统最近推送给管理员的飞书预警", agent.captured_prompts[0])
            self.assertIn("10002085113736", agent.captured_prompts[0])

            # 2) 显式引用预警卡片时，注入引用卡片原文
            asyncio.run(
                orch.handle_staff_ops_message(
                    "忽略这个",
                    staff_id="ou_admin1",
                    channel="feishu",
                    quoted_alert={"title": "引用标题", "body": "审核失败 10002043591054"},
                )
            )
            self.assertIn("管理员引用的飞书预警卡片", agent.captured_prompts[1])
            self.assertIn("10002043591054", agent.captured_prompts[1])

    def test_feishu_bot_async_staff_ops_and_nonempty_timeout_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            storage = Storage(Path(td) / "bot.db")
            sent_cards: list[dict[str, str]] = []

            async def _run() -> None:
                bot = FeishuAppBot(app_id="cli_test", app_secret="sec_test", storage=storage)
                bot.bind_target("ou_admin", "open_id")

                async def _fake_send_alert_card(**kwargs):
                    sent_cards.append({"kind": kwargs.get("kind", ""), "title": kwargs.get("title", ""), "body": kwargs.get("body", "")})
                    return True, 200, ""

                async def _fake_send_formatted(md, **kwargs):
                    sent_cards.append({"kind": kwargs.get("template", ""), "title": kwargs.get("force_card_title", ""), "body": md})
                    return True, 200, ""

                bot.send_alert_card = _fake_send_alert_card  # type: ignore[method-assign]
                bot.send_formatted_reply = _fake_send_formatted  # type: ignore[method-assign]

                # 1) 正常完成：取消 4s 进度提示并发送最终卡片
                async def _ok_exec(sid: str, txt: str, qa=None):
                    return {"reply": f"已处理：{txt}（quoted={bool(qa)}）", "tool_calls": [{"tool": "staff_update_stock"}]}

                bot._staff_ops_executor = _ok_exec
                await bot._run_staff_ops_async(
                    open_id="ou_admin",
                    text="去全部解决它们",
                    reply_target="ou_admin",
                    reply_type="open_id",
                    quoted_ops_alert={"title": "巡检预警", "body": "商品 10002044243746"},
                )
                self.assertEqual(len(sent_cards), 1)
                self.assertIn("quoted=True", sent_cards[0]["body"])

                # 2) 空字符串异常（如 TimeoutError()）必须输出非空类型名
                async def _empty_err_exec(sid: str, txt: str, qa=None):
                    raise asyncio.TimeoutError()

                bot._staff_ops_executor = _empty_err_exec
                await bot._run_staff_ops_async(
                    open_id="ou_admin",
                    text="慢操作",
                    reply_target="ou_admin",
                    reply_type="open_id",
                )
                self.assertEqual(len(sent_cards), 2)
                self.assertIn("180 秒超时", sent_cards[1]["body"])

            asyncio.run(_run())

    def test_sandbox_role_based_tool_quotas(self) -> None:
        sb = ToolSandbox(max_calls_per_turn=8, staff_max_calls_per_turn=20)

        async def _echo(args, ctx):
            return {"ok": True}

        buyer_ctx = BuyerRuntimeContext(buyer_id="b1", actor_role="buyer")
        staff_ctx = BuyerRuntimeContext(buyer_id="s1", actor_role="staff")

        res_buyer = asyncio.run(
            sb.execute(
                tool_name="list_products",
                domain="inventory",
                permission_level=PermissionLevel.L0_READ_PUBLIC,
                fn=_echo,
                args={},
                ctx=buyer_ctx,
                calls_so_far=8,
            )
        )
        self.assertFalse(res_buyer.ok)
        self.assertIn("答复买家", res_buyer.data["error"])

        res_staff_ok = asyncio.run(
            sb.execute(
                tool_name="staff_list_products",
                domain="inventory",
                permission_level=PermissionLevel.L0_READ_PUBLIC,
                fn=_echo,
                args={},
                ctx=staff_ctx,
                calls_so_far=8,
            )
        )
        self.assertTrue(res_staff_ok.ok)

        res_staff_cap = asyncio.run(
            sb.execute(
                tool_name="staff_list_products",
                domain="inventory",
                permission_level=PermissionLevel.L0_READ_PUBLIC,
                fn=_echo,
                args={},
                ctx=staff_ctx,
                calls_so_far=20,
            )
        )
        self.assertFalse(res_staff_cap.ok)
        self.assertIn("答复管理员", res_staff_cap.data["error"])

    def test_patrol_mute_tool_scheduler_filter_and_routes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            temp_storage = Storage(Path(td) / "mute.db")
            adapter = MockShopAdapter()
            adapter._products["P_MUTE"] = {
                "product_id": "P_MUTE",
                "name": "测试静音商品",
                "status": 0,
                "sale_status": "草稿",
                "edit_status": 3,
                "price": 99.0,
                "price_yuan": 99.0,
                "stock": {"S1": 10},
                "total_stock": 10,
                "skus": [],
            }
            rag = LocalKnowledgeRAG(Path(td) / "kb.json", embedding_provider=None)
            reg = build_default_tool_registry(adapter, rag=rag, storage=temp_storage)
            staff_ctx = BuyerRuntimeContext(buyer_id="s1", actor_role="admin")
            buyer_ctx = BuyerRuntimeContext(buyer_id="b1", actor_role="buyer")

            # RBAC: buyer 不得调用 staff_manage_patrol_mute
            dec = PermissionPolicyEngine().authorize_tool_call(
                reg.get("staff_manage_patrol_mute"),
                {"action": "list"},
                buyer_ctx,
                [],
            )
            self.assertFalse(dec.allowed)

            # 静音前巡检应检出 P_MUTE
            sched = OpsScheduler(
                storage=temp_storage,
                adapter=adapter,
                notifier=StaffNotifier(enable_local_os_notify=False),
                settings=app_mod.settings,
            )
            r1 = asyncio.run(sched.run_ops_patrol(notify=False))
            self.assertEqual(r1["audit_failed_count"], 1)

            # 通过工具静音 P_MUTE
            m_res = asyncio.run(
                reg.get("staff_manage_patrol_mute").handler(
                    {"action": "mute", "product_id": "P_MUTE", "reason": "测试商品暂不处理"},
                    staff_ctx,
                )
            )
            self.assertTrue(m_res["ok"])

            r2 = asyncio.run(sched.run_ops_patrol(notify=False))
            self.assertEqual(r2["audit_failed_count"], 0)
            self.assertEqual(r2["muted_count"], 1)

            with mock.patch.object(app_mod, "adapter", adapter), mock.patch.object(
                app_mod.orchestrator, "adapter", adapter
            ), mock.patch.object(app_mod, "storage", temp_storage), mock.patch.object(
                app_mod, "ops_scheduler", sched
            ):
                with TestClient(app_mod.app) as client:
                    h = client.get("/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertTrue(str(h.json()["version"]).startswith("1."))

                    # 公网隧道 IP 403 隔离
                    self.assertEqual(
                        client.get("/api/staff/ops/muted-alerts", headers={"X-Forwarded-For": "8.8.8.8"}).status_code,
                        403,
                    )
                    r_list = client.get("/api/staff/ops/muted-alerts")
                    self.assertEqual(r_list.status_code, 200)
                    self.assertEqual(r_list.json()["count"], 1)

                    r_del = client.delete("/api/staff/ops/muted-alerts/P_MUTE")
                    self.assertEqual(r_del.status_code, 200)
                    self.assertTrue(r_del.json()["removed"])


if __name__ == "__main__":
    unittest.main()
