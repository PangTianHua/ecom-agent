import asyncio
import tempfile
import unittest
import warnings
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app import _extract_wechat_kf_event
from src.agent import (
    BuyerRuntimeContext,
    CardPayload,
    LangGraphEcomAgent,
    PermissionLevel,
    PermissionPolicyEngine,
    SafeMathSandbox,
    SqliteMemoryStore,
    ToolSandbox,
)
from src.agent.memory import extract_objective_slots, trim_messages_safely
from src.agent.sandbox import SafeMathSandboxError, redact_pii_text
from src.channels.mock_shop import MockShopAdapter
from src.orchestrator import SessionOrchestrator
from src.rag import EmbeddingProvider, GeminiEmbeddingProvider, LocalKnowledgeRAG
from src.storage import (
    STATE_AI_ACTIVE,
    STATE_HUMAN_HANDOFF,
    STATE_WAITING_APPROVAL,
    Storage,
)


class TestPermissionsAndSandbox(unittest.IsolatedAsyncioTestCase):
    def test_ast_math_sandbox_accuracy_and_security(self) -> None:
        self.assertEqual(SafeMathSandbox.evaluate("199 * 2 + 60 - 20"), 438.0)
        self.assertEqual(SafeMathSandbox.evaluate("round(159 * 0.85, 2)"), 135.15)
        self.assertEqual(SafeMathSandbox.evaluate("max(0, 199 - 250)"), 0.0)

        malicious = [
            "__import__('os').system('ls')",
            "9 ** 9 ** 9",
            "(1).__class__.__base__",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "1 / 0",
            "x + 1",
        ]
        for expr in malicious:
            with self.assertRaises(SafeMathSandboxError, msg=f"应拦截危险表达式: {expr}"):
                SafeMathSandbox.evaluate(expr)

    def test_pii_redaction(self) -> None:
        raw = "手机 13812345678，身份证 110101199001011234，Bearer sk_live_abcdefghijklmnop"
        redacted, count = redact_pii_text(raw)
        self.assertGreaterEqual(count, 3)
        self.assertIn("138****5678", redacted)
        self.assertNotIn("13812345678", redacted)
        self.assertNotIn("110101199001011234", redacted)
        self.assertNotIn("sk_live_abcdefghijklmnop", redacted)

    async def test_tool_sandbox_timeout_quota_loop_and_idempotency(self) -> None:
        sb = ToolSandbox(default_timeout_s=0.1, max_calls_per_turn=2)
        ctx = BuyerRuntimeContext(buyer_id="buyer_sb_1")

        async def slow_fn(_args, _ctx):
            await asyncio.sleep(0.5)
            return {"ok": True}

        res_timeout = await sb.execute(
            tool_name="slow_tool",
            domain="orders",
            permission_level=PermissionLevel.L1_READ_SCOPED,
            fn=slow_fn,
            args={},
            ctx=ctx,
        )
        self.assertFalse(res_timeout.ok)
        self.assertEqual(res_timeout.status, "timeout")

        async def fast_fn(_args, _ctx):
            return {"phone": "13900001111", "access_token": "secret_token_value_123456"}

        res_ok = await sb.execute(
            tool_name="fast_tool",
            domain="orders",
            permission_level=PermissionLevel.L1_READ_SCOPED,
            fn=fast_fn,
            args={"a": 1},
            ctx=ctx,
            calls_so_far=0,
            idempotent_target_id="AS_001",
        )
        self.assertTrue(res_ok.ok)
        self.assertIn("139****1111", res_ok.llm_content)
        self.assertIn("[REDACTED]", res_ok.llm_content)

        # 60 秒内重复写操作应被幂等拦截
        res_idem = await sb.execute(
            tool_name="fast_tool",
            domain="orders",
            permission_level=PermissionLevel.L1_READ_SCOPED,
            fn=fast_fn,
            args={"a": 1},
            ctx=ctx,
            calls_so_far=0,
            idempotent_target_id="AS_001",
        )
        self.assertFalse(res_idem.ok)
        self.assertEqual(res_idem.status, "idempotent_blocked")

        # 重复参数死循环检测
        res_loop = await sb.execute(
            tool_name="fast_tool",
            domain="orders",
            permission_level=PermissionLevel.L1_READ_SCOPED,
            fn=fast_fn,
            args={"a": 1},
            ctx=ctx,
            seen_signatures=['fast_tool:{"a": 1}'],
        )
        self.assertEqual(res_loop.status, "duplicate_loop")

        # 单轮配额熔断
        res_quota = await sb.execute(
            tool_name="fast_tool",
            domain="orders",
            permission_level=PermissionLevel.L1_READ_SCOPED,
            fn=fast_fn,
            args={"a": 2},
            ctx=ctx,
            calls_so_far=2,
        )
        self.assertEqual(res_quota.status, "quota_exceeded")

    def test_idor_schema_and_role_isolation(self) -> None:
        adapter = MockShopAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            agent = LangGraphEcomAgent(
                adapter,
                rag=LocalKnowledgeRAG(Path(tmp) / "kb.json"),
                memory_store=SqliteMemoryStore(Path(tmp) / "mem.db"),
                checkpoints_db_path=Path(tmp) / "cp.db",
            )
            # 1. 所有工具 Schema 严禁暴露 buyer_id，防模型伪造查他人订单
            for spec in agent.registry.list_all():
                props = spec.to_openai_schema()["function"]["parameters"].get("properties", {})
                self.assertNotIn("buyer_id", props, f"工具 {spec.name} 不应暴露 buyer_id 参数")

            # 2. 买家不可见且无权调用商家专属库存管理扩展位
            inv_spec = agent.registry.get("check_low_stock_alerts")
            self.assertIsNotNone(inv_spec)
            buyer_dec = agent.policy.authorize_tool_call(
                inv_spec, {}, BuyerRuntimeContext(buyer_id="b1", actor_role="buyer"), []
            )
            self.assertFalse(buyer_dec.allowed)
            self.assertEqual(buyer_dec.level, PermissionLevel.L5_DENIED)

            staff_dec = agent.policy.authorize_tool_call(
                inv_spec, {}, BuyerRuntimeContext(buyer_id="s1", actor_role="staff"), []
            )
            self.assertTrue(staff_dec.allowed)

            # 3. 纯表情与问候最小权限 -> 0 工具
            policy = PermissionPolicyEngine()
            self.assertEqual(policy.classify_intent("[Doge]"), "chitchat")
            self.assertEqual(policy.select_allowed_tools("chitchat", "buyer", agent.registry), [])

            # 4. 输出合规校验拦截未付款状态幻觉与「空口谎称已转人工」幻觉
            audit = [{"tool": "list_orders", "result_preview": '[{"status_code": 10, "is_paid": false}]'}]
            fixed, _ = policy.validate_output_compliance("您已经付款成功，马上为您办理退款", audit)
            self.assertIn("待付款", fixed)

            fake_reply = "我们是按次收费 199 元/次。\n\n您的情况我这边已经转人工客服了，人工同事稍后跟您确认。"
            fixed2, rewrote = policy.validate_output_compliance(fake_reply, [], handoff_reason="")
            self.assertTrue(rewrote)
            self.assertIn("199 元/次", fixed2)
            self.assertNotIn("已经转人工客服了", fixed2)
            self.assertIn("回复「转人工」", fixed2)

            # 若确实触发了真实 handoff_reason，则不误改写
            real_fixed, real_rewrote = policy.validate_output_compliance(fake_reply, [], handoff_reason="买家要求转人工")
            self.assertFalse(real_rewrote)
            self.assertEqual(real_fixed, fake_reply)


class TestMemoryAndCardExtraction(unittest.TestCase):
    def test_long_term_memory_conflict_anti_stereotype_and_pii_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SqliteMemoryStore(Path(tmp) / "mem.db", default_ttl_days=30)
            # 冲突覆盖：80平 -> 120平
            store.put_slot("b1", "house_area", "约 80 ㎡")
            store.put_slot("b1", "house_area", "约 120 ㎡")
            mems = store.list_buyer_memories("b1")
            self.assertEqual(len(mems), 1)
            self.assertEqual(mems[0]["value"], "约 120 ㎡")

            # 反刻板印象：禁止非白名单主观性格标签
            self.assertIsNone(store.put_slot("b1", "personality_tag", "爱砍价难缠"))
            # 隐私拦截：禁止手机号、门牌号入库
            self.assertIsNone(store.put_slot("b1", "service_requirement", "联系我13812345678"))
            self.assertIsNone(store.put_slot("b1", "service_requirement", "送到3号楼502室"))

            # 轻量客观槽位抽取
            slots = extract_objective_slots("我家120平开荒保洁，周末上午方便，需要开企业发票")
            keys = {s["slot_key"] for s in slots}
            self.assertIn("house_area", keys)
            self.assertIn("booking_time_pref", keys)
            self.assertIn("invoice_pref", keys)

    def test_tool_pair_safe_trimming(self) -> None:
        msgs = []
        for i in range(12):
            msgs.append(HumanMessage(content=f"q{i}"))
            msgs.append(
                AIMessage(
                    content="",
                    tool_calls=[{"name": "list_products", "args": {}, "id": f"tc_{i}", "type": "tool_call"}],
                )
            )
            msgs.append(ToolMessage(content='{"ok": true}', tool_call_id=f"tc_{i}", name="list_products"))
            msgs.append(AIMessage(content=f"a{i}"))

        trimmed = trim_messages_safely(msgs, max_messages=10)
        self.assertGreater(len(trimmed), 0)
        self.assertNotIsInstance(trimmed[0], ToolMessage)
        self.assertIsInstance(trimmed[0], HumanMessage)

    def test_wechat_card_extraction(self) -> None:
        ev, bid, txt, mid, card = _extract_wechat_kf_event(
            {
                "Event": "commkf_send_msg_to_kf",
                "open_id": "wx_u1",
                "msg_id": "m_prod_1",
                "product_share": {"product_id": "10002044243746", "title": "开荒保洁"},
            }
        )
        self.assertEqual(ev, "commkf_send_msg_to_kf")
        self.assertEqual(bid, "wx_u1")
        self.assertIsNotNone(card)
        assert card is not None
        self.assertEqual(card.card_type, "product")
        self.assertEqual(card.product_id, "10002044243746")

        _, _, _, _, card2 = _extract_wechat_kf_event(
            {
                "Event": "commkf_send_msg_to_kf",
                "open_id": "wx_u1",
                "msg_id": "m_ord_1",
                "order_share": {"order_id": "ORD20261206001"},
            }
        )
        self.assertIsNotNone(card2)
        assert card2 is not None
        self.assertEqual(card2.card_type, "order")
        self.assertEqual(card2.order_id, "ORD20261206001")

        _, _, _, _, card3 = _extract_wechat_kf_event(
            {
                "Event": "commkf_send_msg_to_kf",
                "open_id": "wx_u1",
                "msg_id": "m_img_1",
                "msg_type": "image",
                "image": {"media_id": "MEDIA_123", "pic_url": "https://example.com/a.jpg"},
            }
        )
        self.assertIsNotNone(card3)
        assert card3 is not None
        self.assertEqual(card3.card_type, "image")
        self.assertEqual(card3.media_id, "MEDIA_123")
        self.assertEqual(card3.pic_url, "https://example.com/a.jpg")

    def test_calc_fastpath_and_image_intent_routing(self) -> None:
        policy = PermissionPolicyEngine()
        adapter = MockShopAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            agent = LangGraphEcomAgent(
                adapter,
                rag=LocalKnowledgeRAG(Path(tmp) / "kb.json"),
                memory_store=SqliteMemoryStore(Path(tmp) / "mem.db"),
                checkpoints_db_path=Path(tmp) / "cp.db",
            )
            intent = policy.classify_intent("买2件159元的防晒外套，再用20元满减券，一共多少钱？")
            self.assertEqual(intent, "calc")
            allowed = policy.select_allowed_tools(intent, "buyer", agent.registry)
            self.assertIn("calculate_order_amount", allowed)
            self.assertNotIn("list_products", allowed)
            self.assertNotIn("search_shop_policy", allowed)

            img_aftersale = policy.classify_intent(
                "包装破损了怎么处理",
                card=CardPayload(card_type="image", vision_summary="外箱破损"),
            )
            self.assertEqual(img_aftersale, "aftersale")

    def test_hybrid_rrf_rag_cache_and_fallback(self) -> None:
        class FakeEmbedding(EmbeddingProvider):
            def __init__(self, fail: bool = False) -> None:
                self.fail = fail
                self.doc_calls = 0
                self.query_calls = 0

            @property
            def model_name(self) -> str:
                return "gemini-embedding-2:768"

            def embed_documents(self, docs: list[dict[str, str]]) -> list[list[float]]:
                self.doc_calls += 1
                if self.fail:
                    raise RuntimeError("network timeout")
                out = []
                for d in docs:
                    text = d.get("title", "") + d.get("text", "")
                    out.append([1.0, 0.0] if "发票" in text else [0.0, 1.0])
                return out

            def embed_query(self, text: str) -> list[float]:
                self.query_calls += 1
                if self.fail:
                    raise RuntimeError("network timeout")
                return [1.0, 0.0] if ("报销" in text or "财税" in text) else [0.0, 1.0]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            fake = FakeEmbedding()
            rag = LocalKnowledgeRAG(p / "kb.json", embedding_provider=fake, vector_cache_path=p / "vec.db")
            self.assertIn("hybrid_rrf", rag.mode_name)

            # 首次查询写入文档与 Query 缓存，准确召回发票政策（即便 query 未出现“发票”二字）
            hits1 = rag.search("公司财税凭证怎么领", top_k=2)
            self.assertEqual(hits1[0]["id"], "policy_invoice")
            self.assertEqual(hits1[0]["retrieval"], "hybrid_rrf")
            self.assertEqual(fake.doc_calls, 1)
            self.assertEqual(fake.query_calls, 1)

            # 二次重复查询 100% 命中 SQLite 本地向量缓存（0 次外部 API 调用）
            hits2 = rag.search("公司财税凭证怎么领", top_k=2)
            self.assertEqual(hits2[0]["id"], "policy_invoice")
            self.assertEqual(fake.doc_calls, 1)
            self.assertEqual(fake.query_calls, 1)

            # 模拟跨境网络超时：自动无感退化为纯 BM25，不报错
            failing = FakeEmbedding(fail=True)
            rag_fb = LocalKnowledgeRAG(p / "kb.json", embedding_provider=failing, vector_cache_path=p / "vec2.db")
            hits_fb = rag_fb.search("退货有运费险吗", top_k=2)
            self.assertEqual(hits_fb[0]["id"], "policy_return")
            self.assertEqual(hits_fb[0]["retrieval"], "bm25")

            # 模拟触及日级硬额度熔断（daily_call_limit=1）：超限后 0 次外部调用，自动返回 bm25_quota_guard
            capped_fake = FakeEmbedding()
            rag_cap = LocalKnowledgeRAG(
                p / "kb.json",
                embedding_provider=capped_fake,
                vector_cache_path=p / "vec3.db",
                daily_call_limit=1,
            )
            # 文档初始化已用掉 1 次配额，随后的 Query 调用应被硬熔断拦截
            hits_cap = rag_cap.search("退货政策是什么", top_k=2)
            self.assertEqual(hits_cap[0]["retrieval"], "bm25_quota_guard")
            self.assertEqual(capped_fake.query_calls, 0)
            self.assertTrue(rag_cap.get_embed_quota_status()["quota_exceeded"])

        # 校验 GeminiEmbeddingProvider 请求格式（v2 前缀 vs v1 taskType）
        p_v2 = GeminiEmbeddingProvider(api_key="dummy", model="gemini-embedding-2", output_dimensionality=768)
        req_v2 = p_v2._build_single_request("运费险", is_query=True)
        self.assertNotIn("taskType", req_v2)
        self.assertEqual(req_v2["outputDimensionality"], 768)
        self.assertIn("task: search result | query:", req_v2["content"]["parts"][0]["text"])

        p_v1 = GeminiEmbeddingProvider(api_key="dummy", model="gemini-embedding-001", output_dimensionality=768)
        req_v1 = p_v1._build_single_request("运费险", is_query=True)
        self.assertEqual(req_v1["taskType"], "RETRIEVAL_QUERY")


class TestLangGraphWorkflowAndNativeHITL(unittest.IsolatedAsyncioTestCase):
    async def test_full_hitl_persist_restart_approve_reject_escalate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            storage = Storage(tmp_path / "ecom.db")
            adapter = MockShopAdapter()
            rag = LocalKnowledgeRAG(tmp_path / "kb.json")
            mem_store = SqliteMemoryStore(tmp_path / "mem.db")
            cp_path = tmp_path / "checkpoints.db"

            # 检验零 LangGraphDeprecatedSinceV10 警告
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                agent1 = LangGraphEcomAgent(
                    adapter,
                    rag=rag,
                    memory_store=mem_store,
                    checkpoints_db_path=cp_path,
                )
                await agent1.startup()
                mermaid = agent1.export_mermaid()
                self.assertIn("hitl_approval_node", mermaid)
                self.assertIn("sandbox_tool_gateway", mermaid)

                orch1 = SessionOrchestrator(storage=storage, adapter=adapter, agent=agent1, debounce_seconds=0)

                # 1. 触发大额退款（Mock 订单 AS2026120601 金额 ¥159 > ¥100）-> 触发原生 interrupt()
                res = await orch1.handle_incoming_buyer_message(
                    buyer_id="buyer_demo_001",
                    text="帮我同意退款",
                    bypass_debounce=True,
                )
                self.assertEqual(res["state"], STATE_WAITING_APPROVAL)
                pending = storage.list_approvals(status="PENDING")
                self.assertEqual(len(pending), 1)
                app_id = pending[0]["id"]
                self.assertTrue(await agent1.has_pending_interrupt(thread_id=pending[0]["thread_id"]))

                # 模拟进程重启：关闭 agent1，新建 agent2 指向同一 checkpoints.db
                await agent1.shutdown()

                agent2 = LangGraphEcomAgent(
                    adapter,
                    rag=rag,
                    memory_store=mem_store,
                    checkpoints_db_path=cp_path,
                )
                await agent2.startup()
                orch2 = SessionOrchestrator(storage=storage, adapter=adapter, agent=agent2, debounce_seconds=0)

                # 2. 重启后依然能通过 Command(resume=APPROVE) 精准恢复并执行真实写接口
                decided = await orch2.staff_decide_approval(app_id, "APPROVE", "核实未发货同意")
                self.assertEqual(decided["status"], "APPROVED")
                self.assertEqual(storage.get_session("buyer_demo_001")["state"], STATE_AI_ACTIVE)
                self.assertIn("已同意退款", adapter._aftersales["AS2026120601"]["status"])

                # 3. 测 ESCALATE（审批撤销转人工）与 WAITING_APPROVAL 投诉升级
                await orch2.handle_incoming_buyer_message(
                    buyer_id="buyer_demo_002",
                    text="帮我同意退款",
                    bypass_debounce=True,
                )
                p2 = storage.list_approvals(status="PENDING", buyer_id="buyer_demo_002")[0]
                d2 = await orch2.staff_decide_approval(p2["id"], "ESCALATE", "需要人工核实详情")
                self.assertEqual(d2["status"], "ESCALATED")
                self.assertEqual(storage.get_session("buyer_demo_002")["state"], STATE_HUMAN_HANDOFF)

                # 4. 买家在人工态发“开启AI”自助恢复
                res_back = await orch2.handle_incoming_buyer_message(
                    buyer_id="buyer_demo_002",
                    text="开启AI",
                    bypass_debounce=True,
                )
                self.assertEqual(res_back["state"], STATE_AI_ACTIVE)

                # 5. 买家在审批等待期发“12315投诉”立即升级转人工并关闭挂起断点
                await orch2.handle_incoming_buyer_message(
                    buyer_id="buyer_demo_003",
                    text="帮我同意退款",
                    bypass_debounce=True,
                )
                res_esc = await orch2.handle_incoming_buyer_message(
                    buyer_id="buyer_demo_003",
                    text="太慢了我要打12315投诉你们",
                    bypass_debounce=True,
                )
                self.assertEqual(res_esc["state"], STATE_HUMAN_HANDOFF)
                self.assertEqual(len(storage.list_approvals(status="PENDING", buyer_id="buyer_demo_003")), 0)

                # 6. 测买家遗忘权 + 归档重置（保留长期 vs 清空长期）
                mem_store.put_slot("buyer_demo_002", "house_area", "约 120 ㎡")
                r_keep = orch2.reset_session("buyer_demo_002", clear_long_term=False)
                self.assertEqual(len(mem_store.list_buyer_memories("buyer_demo_002")), 1)
                self.assertGreaterEqual(r_keep["session"]["thread_epoch"], 2)

                await orch2.handle_incoming_buyer_message(
                    buyer_id="buyer_demo_002",
                    text="请忘掉之前我的偏好信息",
                    bypass_debounce=True,
                )
                self.assertEqual(len(mem_store.list_buyer_memories("buyer_demo_002")), 0)

                # 7. 测人工回复防抢话 + 同步写入 Checkpoint
                await orch2.staff_reply("buyer_demo_002", "您好，人工客服为您核实，明天上午10点安排上门。")
                self.assertEqual(storage.get_session("buyer_demo_002")["state"], STATE_HUMAN_HANDOFF)

                # 8. 测日级预算熔断
                agent_budget = LangGraphEcomAgent(
                    adapter,
                    rag=rag,
                    memory_store=mem_store,
                    checkpoints_db_path=cp_path,
                    budget_checker=lambda: True,
                )
                await agent_budget.startup()
                b_res = await agent_budget.invoke_turn(
                    ctx=BuyerRuntimeContext(buyer_id="buyer_budget"),
                    user_text="你们店里有什么商品多少钱？",
                    thread_id="buyer_budget:e1",
                )
                self.assertEqual(b_res.model, "budget_fallback")
                self.assertIn("fallback_node", b_res.graph_trace)

                await agent_budget.shutdown()
                await agent2.shutdown()

            lg_deprecations = [
                w for w in caught if "LangGraphDeprecated" in type(w.message).__name__ or "config_schema" in str(w.message)
            ]
            self.assertEqual(lg_deprecations, [], f"检测到已弃用的 LangGraph API 警告: {lg_deprecations}")


if __name__ == "__main__":
    unittest.main()
