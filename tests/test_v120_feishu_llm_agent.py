from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent.context_manager import ContextCompactor, estimate_text_tokens, split_messages_for_compaction
from src.agent.llm import strip_thinking_only, strip_thinking_tags
from src.agent.permissions import PermissionPolicyEngine
from src.agent.staff_memory import StaffRagMemoryStore
from src.agent.state import BuyerRuntimeContext
from src.agent.tools import StaffActionHooks, build_default_tool_registry
from src.channels.mock_shop import MockShopAdapter
from src.feishu_bot import FeishuAppBot
from src.feishu_formatter import build_feishu_reply_payload, parse_markdown_segments, strip_markdown_to_plain
from src.rag import LocalKnowledgeRAG
from src.storage import STATE_HUMAN_HANDOFF, Storage


class TestV120FeishuLlmAgent(unittest.TestCase):
    def test_feishu_formatter_plain_post_and_native_table(self) -> None:
        # 1. Simple plain text
        mtype, payload = build_feishu_reply_payload("好的，已帮你处理好了。")
        self.assertEqual(mtype, "text")
        self.assertEqual(payload["text"], "好的，已帮你处理好了。")

        # 2. Bold + list -> post without raw **
        md_rich = "### 处理结果\n- **商品**：NVMe 固态硬盘\n- 已补库存到 `50`"
        mtype2, payload2 = build_feishu_reply_payload(md_rich)
        self.assertEqual(mtype2, "post")
        serialized = json.dumps(payload2, ensure_ascii=False)
        self.assertNotIn("**", serialized)
        self.assertNotIn("###", serialized)
        self.assertIn('"style": ["bold"]', serialized)

        # 3. Markdown table -> Card JSON 2.0 native table component
        md_table = (
            "当前在售商品汇总：\n\n"
            "| 商品 | 售价 | 库存 |\n"
            "| --- | --- | --- |\n"
            "| NVMe SSD | ¥399 | 85 |\n"
            "| 240W 数据线 | ¥39.9 | 180 |\n"
        )
        segs = parse_markdown_segments(md_table)
        self.assertEqual([s["type"] for s in segs], ["text", "table"])
        mtype3, payload3 = build_feishu_reply_payload(md_table)
        self.assertEqual(mtype3, "interactive")
        self.assertEqual(payload3.get("schema"), "2.0")
        elements = payload3["body"]["elements"]
        table_el = next(e for e in elements if e["tag"] == "table")
        self.assertEqual(len(table_el["columns"]), 3)
        self.assertEqual(len(table_el["rows"]), 2)
        self.assertEqual(table_el["rows"][0]["c0"], "NVMe SSD")

        # 4. Plain fallback strips separators cleanly
        plain = strip_markdown_to_plain(md_table)
        self.assertIn("NVMe SSD ｜ ¥399 ｜ 85", plain)
        self.assertNotIn("| --- |", plain)

        # 5. strip_thinking_only keeps markdown tables while strip_thinking_tags strips stars
        raw = "<think>内部思考</think>\n**结论**：OK"
        self.assertEqual(strip_thinking_only(raw), "**结论**：OK")
        self.assertEqual(strip_thinking_tags(raw), "结论：OK")

    def test_staff_rag_memory_store_save_search_pin_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = StaffRagMemoryStore(Path(tmp) / "mem.db")
            p1 = store.save_memory(
                "boss1",
                category="preference",
                title="默认补库数量",
                content="低库存预警商品默认补货到 50 件，优先顺丰发货。",
                importance=5,
                tags=["补库", "库存", "快递"],
            )
            store.save_memory(
                "boss1",
                category="decision",
                title="Qi2 支架暂缓",
                content="无线充电支架 10002085113736 缺 3C 证书，暂时保持静音不重提。",
                importance=3,
            )
            self.assertIsNotNone(p1)
            pinned = store.list_pinned_preferences("boss1")
            self.assertEqual(len(pinned), 1)
            self.assertEqual(pinned[0]["title"], "默认补库数量")

            hits = store.search("boss1", "3C 证书 支架", top_k=3)
            self.assertTrue(any(h["title"] == "Qi2 支架暂缓" for h in hits))

            # Secret blocking
            self.assertIsNone(
                store.save_memory("boss1", title="密钥", content="LLM_API_KEY=sk-1234567890abcdef123456")
            )

            self.assertTrue(store.delete_memory("boss1", p1["id"]))
            self.assertEqual(len(store.list_pinned_preferences("boss1")), 0)

    def test_context_compactor_95_threshold_and_tool_pair_safety(self) -> None:
        comp = ContextCompactor()
        msgs = [
            HumanMessage(content="第1轮查商品", id="m1"),
            AIMessage(content="", tool_calls=[{"name": "staff_list_products", "args": {}, "id": "tc1"}], id="m2"),
            ToolMessage(content='{"ok": true}', tool_call_id="tc1", name="staff_list_products", id="m3"),
            AIMessage(content="共 4 款在售商品", id="m4"),
            HumanMessage(content="第2轮查待办", id="m5"),
            AIMessage(content="有 1 笔待审批", id="m6"),
            HumanMessage(content="第3轮补库", id="m7"),
            AIMessage(content="已补库 50 件", id="m8"),
        ]
        older, kept = split_messages_for_compaction(msgs, keep_recent_turns=1)
        self.assertGreater(len(older), 0)
        self.assertFalse(isinstance(kept[0], ToolMessage))
        self.assertEqual(len(older) + len(kept), len(msgs))

        need_low, _, pct_low = comp.should_auto_compact(msgs, context_window=196608, threshold=0.95)
        self.assertFalse(need_low)
        self.assertLess(pct_low, 5.0)

        need_high, _, pct_high = comp.should_auto_compact(
            msgs,
            context_window=10000,
            threshold=0.95,
            last_prompt_tokens=9600,
        )
        self.assertTrue(need_high)
        self.assertGreaterEqual(pct_high, 95.0)

        self.assertGreater(estimate_text_tokens("你好世界测试1234"), 0)

        # Fallback rule compaction works without LLM
        res = asyncio.run(
            comp.compact_messages(older, kept_msgs=kept, context_window=10000, chat_model=None)
        )
        self.assertIn("压缩摘要", res["summary_text"])
        self.assertEqual(res["older_count"], len(older))

    def test_staff_workspace_tools_rbac_and_anti_cross_customer_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            st = Storage(tmp_path / "t.db")
            st.ensure_session("buyer_A", channel="wechat")
            st.update_session_remark("buyer_A", remark="张先生")
            st.set_session_state("buyer_A", STATE_HUMAN_HANDOFF, "人工A")
            st.ensure_session("buyer_B", channel="wechat")
            st.update_session_remark("buyer_B", remark="李女士")
            st.set_session_state("buyer_B", STATE_HUMAN_HANDOFF, "人工B")

            rag = LocalKnowledgeRAG(tmp_path / "kb.json", vector_cache_path=tmp_path / "vec.db")
            mem = StaffRagMemoryStore(tmp_path / "mem.db")
            replied = []

            async def _reply_hook(bid: str, msg: str, auto_pause_ai: bool = True):
                replied.append((bid, msg, auto_pause_ai))
                return {"ok": True}

            hooks = StaffActionHooks(reply_to_buyer=_reply_hook)
            adapter = MockShopAdapter()
            reg = build_default_tool_registry(
                adapter,
                rag,
                storage=st,
                staff_memory=mem,
                staff_hooks=hooks,
            )

            # 1. RBAC: buyer CANNOT access any staff_* workspace tool
            buyer_tools = set(reg.list_names_for_role("buyer"))
            for name in (
                "staff_list_sessions",
                "staff_reply_to_buyer",
                "staff_decide_approval",
                "staff_upsert_kb",
                "staff_save_memory",
                "staff_compact_context",
            ):
                self.assertNotIn(name, buyer_tools)

            # 2. Staff Domain Router trims tools dynamically
            policy = PermissionPolicyEngine()
            kb_tools = set(policy.select_staff_allowed_tools("修改知识库保洁条款", reg))
            self.assertIn("staff_upsert_kb", kb_tools)
            self.assertNotIn("staff_ship_order", kb_tools)

            # 3. Anti-cross-customer guard when multiple handoffs and empty target
            staff_ctx = BuyerRuntimeContext(buyer_id="staff_ops:admin", channel="feishu", actor_role="staff")
            spec = reg.get("staff_reply_to_buyer")
            out_amb = json.loads(
                asyncio.run(spec.handler({"buyer_query": "", "message": "好的"}, staff_ctx))
            )
            self.assertFalse(out_amb["ok"])
            self.assertIn("防串人", out_amb["errmsg"])
            self.assertEqual(len(replied), 0)

            # 4. Unambiguous customer name -> executes immediately
            out_ok = json.loads(
                asyncio.run(spec.handler({"buyer_query": "张先生", "message": "明天十点上门"}, staff_ctx))
            )
            self.assertTrue(out_ok["ok"])
            self.assertEqual(replied, [("buyer_A", "明天十点上门", True)])

    def test_feishu_bot_llm_first_routing_and_manual_compact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = Storage(Path(tmp) / "t.db")
            st.set_setting("feishu_receive_id", "ou_boss_1")
            st.set_setting("feishu_receive_id_type", "open_id")

            loop = asyncio.new_event_loop()
            llm_calls = []
            compact_calls = []
            replied_direct = []

            async def _fake_ops(sid: str, txt: str, qa=None):
                llm_calls.append((sid, txt, qa))
                return {"reply": "好的，已处理完成。", "tool_calls": []}

            async def _fake_compact(sid: str):
                compact_calls.append(sid)
                return {
                    "compacted": True,
                    "older_count": 10,
                    "kept_count": 4,
                    "before_pct": 62.0,
                    "after_pct": 12.0,
                    "before_tokens": 12000,
                    "after_tokens": 2300,
                    "distilled_count": 1,
                }

            async def _fake_reply(bid: str, txt: str, auto_pause_ai: bool = True):
                replied_direct.append((bid, txt))
                return {"ok": True}

            sent_formatted = []

            bot = FeishuAppBot(
                app_id="cli_test",
                app_secret="sec_test",
                storage=st,
                staff_ops_executor=_fake_ops,
                staff_compact_executor=_fake_compact,
                reply_executor=_fake_reply,
            )
            bot._main_loop = loop
            bot._send_card_sync = lambda **kw: None

            async def _capture_send(md, **_kw):
                sent_formatted.append(md)
                return True, 200, ""

            bot.send_formatted_reply = _capture_send

            def _make_ev(mid: str, text: str, parent_id: str = ""):
                ev = MagicMock()
                ev.event.sender.sender_id.open_id = "ou_boss_1"
                ev.event.message.message_id = mid
                ev.event.message.message_type = "text"
                ev.event.message.chat_id = "oc_1"
                ev.event.message.chat_type = "p2p"
                ev.event.message.parent_id = parent_id
                ev.event.message.root_id = ""
                ev.event.message.content = json.dumps({"text": text}, ensure_ascii=False)
                return ev

            # Link a buyer card message
            st.ensure_session("buyer_1", channel="wechat")
            st.update_session_remark("buyer_1", remark="老王")
            st.link_feishu_message("om_card_1", "buyer_1")

            # 1. Natural language approval goes directly to LLM in LLM-First mode
            bot._handle_incoming_message(_make_ev("m1", "同意 #1 退款吧"))
            # 2. Manual compact command triggers compactor
            bot._handle_incoming_message(_make_ev("m2", "压缩"))
            # 3. Quoted buyer card plain text sends directly to buyer (0 LLM)
            bot._handle_incoming_message(_make_ev("m3", "马上帮您安排", parent_id="om_card_1"))
            # 4. Quoted buyer card with "帮我分析" goes to LLM with buyer context
            bot._handle_incoming_message(_make_ev("m4", "帮我分析他想干嘛", parent_id="om_card_1"))

            async def _drain():
                await asyncio.sleep(0.15)

            loop.run_until_complete(_drain())
            loop.close()

            self.assertEqual(len(llm_calls), 2)
            self.assertEqual(llm_calls[0][1], "同意 #1 退款吧")
            self.assertIn("老王", llm_calls[1][2]["title"])
            self.assertEqual(compact_calls, ["ou_boss_1"])
            self.assertTrue(any("已完成上下文压缩" in s for s in sent_formatted))
            self.assertEqual(replied_direct, [("buyer_1", "马上帮您安排")])


if __name__ == "__main__":
    unittest.main()
