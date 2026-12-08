import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from src.agent.sandbox import redact_pii_obj

STATE_AI_ACTIVE = "AI_ACTIVE"
STATE_WAITING_APPROVAL = "WAITING_APPROVAL"
STATE_HUMAN_HANDOFF = "HUMAN_HANDOFF"


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


class Storage:
    """零依赖 SQLite 存储层（保持接口清晰，后续可无缝替换为 PostgreSQL）"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    buyer_id TEXT PRIMARY KEY,
                    channel TEXT NOT NULL DEFAULT 'web_sim',
                    state TEXT NOT NULL DEFAULT 'AI_ACTIVE',
                    handoff_reason TEXT DEFAULT '',
                    unread_count INTEGER NOT NULL DEFAULT 0,
                    remark TEXT DEFAULT '',
                    note TEXT DEFAULT '',
                    thread_epoch INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    buyer_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls_json TEXT DEFAULT '[]',
                    graph_trace_json TEXT DEFAULT '[]',
                    msg_id TEXT DEFAULT '',
                    latency_ms REAL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_buyer ON messages(buyer_id, id);
                CREATE INDEX IF NOT EXISTS idx_messages_msgid ON messages(msg_id);

                CREATE TABLE IF NOT EXISTS approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    buyer_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    decision_note TEXT DEFAULT '',
                    thread_id TEXT DEFAULT '',
                    interrupt_id TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    decided_at TEXT DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals(status, id);

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    source TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_usage (
                    day TEXT PRIMARY KEY,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    requests INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # 兼容已有老库：无损增量迁移新增列
            session_cols = {r["name"] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "remark" not in session_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN remark TEXT DEFAULT ''")
            if "note" not in session_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN note TEXT DEFAULT ''")
            if "thread_epoch" not in session_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN thread_epoch INTEGER NOT NULL DEFAULT 1")

            msg_cols = {r["name"] for r in conn.execute("PRAGMA table_info(messages)").fetchall()}
            if "graph_trace_json" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN graph_trace_json TEXT DEFAULT '[]'")

            app_cols = {r["name"] for r in conn.execute("PRAGMA table_info(approvals)").fetchall()}
            if "thread_id" not in app_cols:
                conn.execute("ALTER TABLE approvals ADD COLUMN thread_id TEXT DEFAULT ''")
            if "interrupt_id" not in app_cols:
                conn.execute("ALTER TABLE approvals ADD COLUMN interrupt_id TEXT DEFAULT ''")

    def ensure_session(self, buyer_id: str, channel: str = "web_sim") -> dict[str, Any]:
        ts = now_iso()
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE buyer_id = ?", (buyer_id,)).fetchone()
            if row:
                return dict(row)
            conn.execute(
                """
                INSERT INTO sessions (buyer_id, channel, state, handoff_reason, unread_count, thread_epoch, created_at, updated_at)
                VALUES (?, ?, ?, '', 0, 1, ?, ?)
                """,
                (buyer_id, channel, STATE_AI_ACTIVE, ts, ts),
            )
            row = conn.execute("SELECT * FROM sessions WHERE buyer_id = ?", (buyer_id,)).fetchone()
            return dict(row)

    def get_session(self, buyer_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE buyer_id = ?", (buyer_id,)).fetchone()
            return dict(row) if row else None

    def get_thread_id(self, buyer_id: str) -> str:
        session = self.ensure_session(buyer_id)
        epoch = int(session.get("thread_epoch") or 1)
        return f"{buyer_id}:e{epoch}"

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT s.*,
                       (SELECT content FROM messages m WHERE m.buyer_id = s.buyer_id ORDER BY m.id DESC LIMIT 1) AS last_message
                FROM sessions s
                ORDER BY s.updated_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def set_session_state(self, buyer_id: str, state: str, handoff_reason: str = "") -> dict[str, Any]:
        self.ensure_session(buyer_id)
        ts = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET state = ?, handoff_reason = ?, updated_at = ?
                WHERE buyer_id = ?
                """,
                (state, handoff_reason, ts, buyer_id),
            )
            row = conn.execute("SELECT * FROM sessions WHERE buyer_id = ?", (buyer_id,)).fetchone()
            return dict(row)

    def bump_unread(self, buyer_id: str, delta: int = 1) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE sessions SET unread_count = MAX(0, unread_count + ?), updated_at = ? WHERE buyer_id = ?",
                (delta, now_iso(), buyer_id),
            )

    def clear_unread(self, buyer_id: str) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE sessions SET unread_count = 0 WHERE buyer_id = ?", (buyer_id,))

    def update_session_remark(self, buyer_id: str, remark: str, note: str = "") -> dict[str, Any]:
        """更新客户备注名与备忘信息（重置聊天记录时会保留备注）"""
        self.ensure_session(buyer_id)
        with self._conn() as conn:
            conn.execute(
                "UPDATE sessions SET remark = ?, note = ? WHERE buyer_id = ?",
                (remark.strip(), note.strip(), buyer_id),
            )
            row = conn.execute("SELECT * FROM sessions WHERE buyer_id = ?", (buyer_id,)).fetchone()
        return dict(row)

    def has_msg_id(self, msg_id: str) -> bool:
        if not msg_id:
            return False
        with self._conn() as conn:
            row = conn.execute("SELECT 1 FROM messages WHERE msg_id = ? LIMIT 1", (msg_id,)).fetchone()
        return row is not None

    def reset_session(self, buyer_id: str) -> dict[str, Any]:
        """
        归档式清空：
        1. 先读取完整历史消息与审批单（写事务外原子写盘至 data/archives/*.json，带毫秒与随机后缀防撞名）；
        2. 清空当前活跃上下文并将状态重置为 AI_ACTIVE；
        3. 递增 thread_epoch，令 LangGraph Checkpointer 立刻开启全新干净线程记忆。
        """
        session = self.ensure_session(buyer_id)
        ts = now_iso()
        archive_path_str = ""
        archive_payload: dict[str, Any] | None = None

        with self._conn() as conn:
            msg_rows = conn.execute(
                "SELECT * FROM messages WHERE buyer_id = ? ORDER BY id ASC", (buyer_id,)
            ).fetchall()
            app_rows = conn.execute(
                "SELECT * FROM approvals WHERE buyer_id = ? ORDER BY id ASC", (buyer_id,)
            ).fetchall()

            if msg_rows or app_rows:
                messages_dump = []
                for r in msg_rows:
                    item = dict(r)
                    item["tool_calls"] = json.loads(item.pop("tool_calls_json") or "[]")
                    item["graph_trace"] = json.loads(item.pop("graph_trace_json", "[]") or "[]")
                    messages_dump.append(item)

                approvals_dump = []
                for r in app_rows:
                    item = dict(r)
                    item["payload"] = json.loads(item.pop("payload_json") or "{}")
                    approvals_dump.append(item)

                archive_payload = {
                    "archived_at": ts,
                    "buyer_id": buyer_id,
                    "session_before_reset": session,
                    "message_count": len(messages_dump),
                    "messages": messages_dump,
                    "approvals": approvals_dump,
                }

            deleted_msgs = conn.execute("DELETE FROM messages WHERE buyer_id = ?", (buyer_id,)).rowcount
            deleted_apps = conn.execute("DELETE FROM approvals WHERE buyer_id = ?", (buyer_id,)).rowcount
            conn.execute(
                """
                UPDATE sessions
                SET state = ?, handoff_reason = '', unread_count = 0,
                    thread_epoch = COALESCE(thread_epoch, 1) + 1, updated_at = ?
                WHERE buyer_id = ?
                """,
                (STATE_AI_ACTIVE, ts, buyer_id),
            )
            row = conn.execute("SELECT * FROM sessions WHERE buyer_id = ?", (buyer_id,)).fetchone()

        # 在 SQLite 写事务外落盘归档文件，避免长事务持锁，并加随机后缀防 1 秒内并发覆盖
        if archive_payload is not None:
            archive_dir = self.db_path.parent / "archives"
            archive_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_bid = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in buyer_id)[:48]
            archive_file = archive_dir / f"{stamp}_{uuid.uuid4().hex[:6]}_{safe_bid}.json"
            tmp_file = archive_file.with_suffix(".tmp")
            tmp_file.write_text(json.dumps(archive_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_file.replace(archive_file)
            try:
                archive_path_str = str(archive_file.relative_to(self.db_path.parent.parent))
            except ValueError:
                archive_path_str = str(archive_file)

        return {
            "session": dict(row) if row else session,
            "deleted_messages": deleted_msgs,
            "deleted_approvals": deleted_apps,
            "archive_file": archive_path_str,
        }

    def add_message(
        self,
        buyer_id: str,
        role: str,
        content: str,
        tool_calls: list[dict[str, Any]] | None = None,
        graph_trace: list[str] | None = None,
        msg_id: str = "",
        latency_ms: float = 0.0,
        channel: str = "web_sim",
    ) -> dict[str, Any]:
        self.ensure_session(buyer_id, channel=channel)
        ts = now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (buyer_id, role, content, tool_calls_json, graph_trace_json, msg_id, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    buyer_id,
                    role,
                    content,
                    json.dumps(tool_calls or [], ensure_ascii=False),
                    json.dumps(graph_trace or [], ensure_ascii=False),
                    msg_id,
                    latency_ms,
                    ts,
                ),
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE buyer_id = ?", (ts, buyer_id))
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
        item = dict(row)
        item["tool_calls"] = json.loads(item.pop("tool_calls_json") or "[]")
        item["graph_trace"] = json.loads(item.pop("graph_trace_json", "[]") or "[]")
        return item

    def list_messages(self, buyer_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """返回该买家最新的 limit 条消息，并按时间正序排列"""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages WHERE buyer_id = ? ORDER BY id DESC LIMIT ?
                ) sub
                ORDER BY id ASC
                """,
                (buyer_id, limit),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["tool_calls"] = json.loads(item.pop("tool_calls_json") or "[]")
            item["graph_trace"] = json.loads(item.pop("graph_trace_json", "[]") or "[]")
            result.append(item)
        return result

    def get_message(self, msg_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["tool_calls"] = json.loads(item.pop("tool_calls_json") or "[]")
        item["graph_trace"] = json.loads(item.pop("graph_trace_json", "[]") or "[]")
        return item

    def list_messages_around(
        self,
        buyer_id: str,
        msg_id: int,
        *,
        before: int = 4,
        after: int = 2,
    ) -> list[dict[str, Any]]:
        """获取指定消息前后若干条上下文消息（用于一键排错快照定位）"""
        with self._conn() as conn:
            prev_rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages WHERE buyer_id = ? AND id <= ? ORDER BY id DESC LIMIT ?
                ) sub ORDER BY id ASC
                """,
                (buyer_id, msg_id, before + 1),
            ).fetchall()
            next_rows = conn.execute(
                "SELECT * FROM messages WHERE buyer_id = ? AND id > ? ORDER BY id ASC LIMIT ?",
                (buyer_id, msg_id, after),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in [*prev_rows, *next_rows]:
            item = dict(r)
            item["tool_calls"] = json.loads(item.pop("tool_calls_json") or "[]")
            item["graph_trace"] = json.loads(item.pop("graph_trace_json", "[]") or "[]")
            out.append(item)
        return out

    def create_approval(
        self,
        buyer_id: str,
        action_type: str,
        summary: str,
        payload: dict[str, Any],
        *,
        thread_id: str = "",
        interrupt_id: str = "",
    ) -> dict[str, Any]:
        ts = now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO approvals (buyer_id, action_type, summary, payload_json, status, thread_id, interrupt_id, created_at)
                VALUES (?, ?, ?, ?, 'PENDING', ?, ?, ?)
                """,
                (
                    buyer_id,
                    action_type,
                    summary,
                    json.dumps(payload, ensure_ascii=False),
                    thread_id,
                    interrupt_id,
                    ts,
                ),
            )
            row = conn.execute("SELECT * FROM approvals WHERE id = ?", (cur.lastrowid,)).fetchone()
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def get_approval(self, approval_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def list_approvals(self, status: str | None = None, buyer_id: str | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if buyer_id:
            clauses.append("buyer_id = ?")
            params.append(buyer_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM approvals {where} ORDER BY id DESC LIMIT 50",
                tuple(params),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["payload"] = json.loads(item.pop("payload_json"))
            out.append(item)
        return out

    def claim_approval_for_processing(self, approval_id: int) -> dict[str, Any] | None:
        """原子抢占待审批工单（PENDING -> PROCESSING），彻底杜绝双击或并发请求引发二次退款竞态"""
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE approvals SET status = 'PROCESSING' WHERE id = ? AND status = 'PENDING'",
                (approval_id,),
            )
            if cur.rowcount != 1:
                return None
            row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def revert_approval_to_pending(self, approval_id: int, note: str = "") -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE approvals SET status = 'PENDING', decision_note = ? WHERE id = ? AND status = 'PROCESSING'",
                (note, approval_id),
            )

    def decide_approval(self, approval_id: int, status: str, note: str = "") -> dict[str, Any] | None:
        ts = now_iso()
        with self._conn() as conn:
            conn.execute(
                "UPDATE approvals SET status = ?, decision_note = ?, decided_at = ? WHERE id = ?",
                (status, note, ts, approval_id),
            )
            row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def record_daily_usage(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        requests: int = 1,
    ) -> dict[str, Any]:
        day = today_str()
        ts = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO daily_usage (day, prompt_tokens, completion_tokens, total_tokens, requests, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                    completion_tokens = completion_tokens + excluded.completion_tokens,
                    total_tokens = total_tokens + excluded.total_tokens,
                    requests = requests + excluded.requests,
                    updated_at = excluded.updated_at
                """,
                (day, int(prompt_tokens), int(completion_tokens), int(total_tokens), int(requests), ts),
            )
            row = conn.execute("SELECT * FROM daily_usage WHERE day = ?", (day,)).fetchone()
        return dict(row) if row else {}

    def get_daily_usage(self, day: str | None = None) -> dict[str, Any]:
        target_day = day or today_str()
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM daily_usage WHERE day = ?", (target_day,)).fetchone()
        if not row:
            return {
                "day": target_day,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "requests": 0,
                "updated_at": "",
            }
        return dict(row)

    def add_event(self, kind: str, source: str, detail: Any) -> None:
        safe_detail, _ = redact_pii_obj(detail)
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO events (kind, source, detail_json, created_at) VALUES (?, ?, ?, ?)",
                (kind, source, json.dumps(safe_detail, ensure_ascii=False), now_iso()),
            )
            conn.execute(
                "DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT 200)"
            )

    def list_events(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["detail"] = json.loads(item.pop("detail_json"))
            out.append(item)
        return out
