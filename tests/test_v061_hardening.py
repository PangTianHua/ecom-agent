from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app as app_mod
from scripts.pb_ops_watchdog import (
    backup_sqlite_daily,
    check_cpolar_url_drift,
    rotate_logs_copytruncate,
)
from src.agent.memory import extract_booking_fields
from src.feishu_bot import FeishuAppBot
from src.orchestrator import SessionOrchestrator
from src.rag import LocalKnowledgeRAG, OpenAICompatibleEmbeddingProvider
from src.storage import STATE_HUMAN_HANDOFF, Storage


class TestV061Hardening(unittest.TestCase):
    def test_rag_circuit_breaker_and_punctuation_skip(self) -> None:
        call_count = 0

        class BrokenProvider(OpenAICompatibleEmbeddingProvider):
            def embed_documents(self, docs, *, timeout_override=None):
                nonlocal call_count
                call_count += 1
                raise RuntimeError("simulated embed_server hang")

            def embed_query(self, text: str) -> list[float]:
                nonlocal call_count
                call_count += 1
                raise RuntimeError("simulated embed_server hang")

        with tempfile.TemporaryDirectory() as tmp:
            rag = LocalKnowledgeRAG(
                Path(tmp) / "kb.json",
                embedding_provider=BrokenProvider(base_url="http://127.0.0.1:18766"),
                vector_cache_path=Path(tmp) / "vec.db",
            )
            # 纯标点查询不应调嵌入，也不应给全库打 1.0 分
            self.assertEqual(rag.search("？？？", top_k=3), [])
            self.assertEqual(call_count, 0)

            # 连续失败 2 次后开启 60s 熔断，第 3 次直接秒级降级 BM25，零远程调用
            r1 = rag.search("开荒保洁怎么预约", top_k=2)
            r2 = rag.search("电子发票怎么开", top_k=2)
            self.assertEqual(r1[0]["retrieval"], "bm25")
            self.assertEqual(r2[0]["retrieval"], "bm25")
            self.assertEqual(call_count, 2)
            self.assertTrue(rag.get_embed_quota_status()["circuit_open"])

            r3 = rag.search("退货运费险", top_k=2)
            self.assertEqual(r3[0]["retrieval"], "bm25")
            self.assertEqual(call_count, 2)  # 熔断期内不再请求故障服务

    def test_resume_ai_command_rejects_negative_complaints(self) -> None:
        self.assertFalse(SessionOrchestrator._is_resume_ai_command("不要智能客服了"))
        self.assertFalse(SessionOrchestrator._is_resume_ai_command("你们智能客服太笨了"))
        self.assertFalse(SessionOrchestrator._is_resume_ai_command("别让智能客服回我"))
        self.assertFalse(SessionOrchestrator._is_resume_ai_command("智能客服真垃圾"))
        self.assertFalse(SessionOrchestrator._is_resume_ai_command("不要恢复AI"))

        self.assertTrue(SessionOrchestrator._is_resume_ai_command("恢复AI"))
        self.assertTrue(SessionOrchestrator._is_resume_ai_command("开启ai"))
        self.assertTrue(SessionOrchestrator._is_resume_ai_command("切回智能客服"))
        self.assertTrue(SessionOrchestrator._is_resume_ai_command("退出人工"))

    def test_booking_reschedule_and_pet_notes_extraction(self) -> None:
        f1 = extract_booking_fields(
            "朝阳区大概320平复式别墅开荒保洁，后天上午10点，家里两只猫需要宠物除毛",
            has_existing_draft=False,
        )
        self.assertEqual(f1.get("service_type"), "开荒保洁")
        self.assertEqual(f1.get("district"), "朝阳区")
        self.assertEqual(f1.get("preferred_time"), "后天上午10点")
        self.assertIn("宠物除毛", f1.get("special_notes", ""))

        # 改期场景：同一句同时出现旧时间与新时间，必须提取改期后的新时间
        f2 = extract_booking_fields(
            "后天上午临时有点事，上门时间改到大后天下午2点吧",
            has_existing_draft=True,
        )
        self.assertEqual(f2.get("preferred_time"), "大后天下午2点")

    def test_feishu_anti_cross_customer_guard_on_multiple_handoffs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = Storage(Path(tmp) / "t.db")
            storage.ensure_session("buyer_A", channel="wechat")
            storage.update_session_remark("buyer_A", remark="张先生")
            storage.set_session_state("buyer_A", STATE_HUMAN_HANDOFF, "人工咨询A")
            storage.ensure_session("buyer_B", channel="wechat")
            storage.update_session_remark("buyer_B", remark="李女士")
            storage.set_session_state("buyer_B", STATE_HUMAN_HANDOFF, "人工咨询B")
            storage.set_setting("feishu_receive_id", "ou_owner_123")
            storage.set_setting("feishu_receive_id_type", "open_id")
            storage.set_setting("feishu_active_buyer_id", "buyer_B")

            sent_cards: list[dict] = []
            replied_to: list[tuple[str, str]] = []

            bot = FeishuAppBot(app_id="cli_test", app_secret="sec_test", storage=storage)
            bot._send_card_sync = lambda **kw: sent_cards.append(kw)
            bot._execute_wechat_reply = lambda **kw: replied_to.append((kw["buyer_id"], kw["text"]))

            def make_event(msg_id: str, text: str):
                ev = MagicMock()
                ev.event.sender.sender_id.open_id = "ou_owner_123"
                ev.event.message.message_id = msg_id
                ev.event.message.chat_id = "oc_chat"
                ev.event.message.parent_id = ""
                ev.event.message.root_id = ""
                ev.event.message.message_type = "text"
                ev.event.message.content = f'{{"text": "{text}"}}'
                return ev

            # 1. 多客接管下裸发「回复 好的」-> 拦截并警告防串人，绝不发错给任何买家
            bot._handle_incoming_message(make_event("m1", "回复 好的马上安排"))
            self.assertEqual(len(replied_to), 0)
            self.assertTrue(any("防串人拦截" in c["title"] for c in sent_cards))

            # 2. 明确指定客户名「回复 张先生 好的马上安排」-> 精准发送给 buyer_A
            bot._handle_incoming_message(make_event("m2", "回复 张先生 好的马上安排"))
            self.assertEqual(replied_to, [("buyer_A", "好的马上安排")])

    def test_public_docs_disabled_and_nontext_wechat_fallback(self) -> None:
        client = TestClient(app_mod.app)
        self.assertEqual(client.get("/docs").status_code, 404)
        self.assertEqual(client.get("/openapi.json").status_code, 404)

        _, bid, text, _, _ = app_mod._extract_wechat_kf_event(
            {"open_id": "u_voice_1", "msg_type": "voice", "msg_id": "mv1"}
        )
        self.assertEqual(bid, "u_voice_1")
        self.assertIn("语音", text)

    def test_pb_ops_watchdog_drift_backup_and_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            logs_dir = root / "logs"
            backups_dir = root / "backups"
            data_dir.mkdir()
            logs_dir.mkdir()

            # 1. cpolar 域名初始化与漂移告警
            log_file = logs_dir / "cpolar.out.log"
            state_file = data_dir / ".last_cpolar_url"
            alerts: list[tuple[str, str]] = []
            log_file.write_text('level=info msg="Tunnel established at https://aaa.r16.vip.cpolar.cn"\n', encoding="utf-8")
            r1 = check_cpolar_url_drift(
                log_path=log_file,
                state_file=state_file,
                notify_fn=lambda title, body: alerts.append((title, body)),
                api_url="http://127.0.0.1:1/nonexistent",
            )
            self.assertEqual(r1["status"], "initialized")
            self.assertEqual(len(alerts), 0)

            log_file.write_text(
                'level=info msg="Tunnel established at https://bbb.r16.vip.cpolar.cn"\n', encoding="utf-8"
            )
            r2 = check_cpolar_url_drift(
                log_path=log_file,
                state_file=state_file,
                notify_fn=lambda title, body: alerts.append((title, body)),
                api_url="http://127.0.0.1:1/nonexistent",
            )
            self.assertTrue(r2["changed"])
            self.assertEqual(len(alerts), 1)
            self.assertIn("https://bbb.r16.vip.cpolar.cn/webhook/wechat", alerts[0][1])

            # 2. SQLite 每日在线备份
            db_path = data_dir / "ecom_agent.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE t (x INT)")
            conn.execute("INSERT INTO t VALUES (42)")
            conn.commit()
            conn.close()
            (data_dir / "knowledge_base.json").write_text("[]", encoding="utf-8")

            b1 = backup_sqlite_daily(data_dir, backups_dir)
            self.assertEqual(b1["status"], "backed_up")
            self.assertEqual(b1["files"], 2)
            b2 = backup_sqlite_daily(data_dir, backups_dir)
            self.assertEqual(b2["status"], "already_backed_up")

            # 3. 日志安全轮转
            big_log = logs_dir / "test.log"
            big_log.write_bytes(b"A" * 2048)
            rotated = rotate_logs_copytruncate(logs_dir, max_bytes=1024)
            self.assertEqual(rotated, ["test.log"])
            self.assertEqual(big_log.stat().st_size, 0)
            self.assertEqual((logs_dir / "test.log.1").stat().st_size, 2048)


if __name__ == "__main__":
    unittest.main()
