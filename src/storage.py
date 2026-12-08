import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

STATE_AI_ACTIVE = "AI_ACTIVE"
STATE_WAITING_APPROVAL = "WAITING_APPROVAL"
STATE_HUMAN_HANDOFF = "HUMAN_HANDOFF"


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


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
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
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
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    buyer_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls_json TEXT DEFAULT '[]',
                    msg_id TEXT DEFAULT '',
                    latency_ms REAL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_buyer ON messages(buyer_id, id);

                CREATE TABLE IF NOT EXISTS approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    buyer_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    decision_note TEXT DEFAULT '',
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
                """
            )
            # 兼容已有老库：无损补充 remark / note 字段
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "remark" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN remark TEXT DEFAULT ''")
            if "note" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN note TEXT DEFAULT ''")

    def ensure_session(self, buyer_id: str, channel: str = "web_sim") -> dict[str, Any]:
        ts = now_iso()
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE buyer_id = ?", (buyer_id,)).fetchone()
            if row:
                return dict(row)
            conn.execute(
                """
                INSERT INTO sessions (buyer_id, channel, state, handoff_reason, unread_count, created_at, updated_at)
                VALUES (?, ?, ?, '', 0, ?, ?)
                """,
                (buyer_id, channel, STATE_AI_ACTIVE, ts, ts),
            )
            row = conn.execute("SELECT * FROM sessions WHERE buyer_id = ?", (buyer_id,)).fetchone()
            return dict(row)

    def get_session(self, buyer_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE buyer_id = ?", (buyer_id,)).fetchone()
            return dict(row) if row else None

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

    def reset_session(self, buyer_id: str) -> dict[str, Any]:
        """
        归档式清空：先把该买家的完整历史消息与审批单原样保存至 data/archives/*.json（供后续 Badcase 分析/Eval 使用），
        再清空当前活跃上下文并将状态重置为 AI_ACTIVE，模拟全新客户对话。
        """
        session = self.ensure_session(buyer_id)
        ts = now_iso()
        archive_path_str = ""

        with self._conn() as conn:
            msg_rows = conn.execute(
                "SELECT * FROM messages WHERE buyer_id = ? ORDER BY id ASC", (buyer_id,)
            ).fetchall()
            app_rows = conn.execute(
                "SELECT * FROM approvals WHERE buyer_id = ? ORDER BY id ASC", (buyer_id,)
            ).fetchall()

            if msg_rows or app_rows:
                archive_dir = self.db_path.parent / "archives"
                archive_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                safe_bid = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in buyer_id)
                archive_file = archive_dir / f"{stamp}_{safe_bid}.json"

                messages_dump = []
                for r in msg_rows:
                    item = dict(r)
                    item["tool_calls"] = json.loads(item.pop("tool_calls_json") or "[]")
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
                archive_file.write_text(
                    json.dumps(archive_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                archive_path_str = str(archive_file.relative_to(self.db_path.parent.parent))

            deleted_msgs = conn.execute("DELETE FROM messages WHERE buyer_id = ?", (buyer_id,)).rowcount
            deleted_apps = conn.execute("DELETE FROM approvals WHERE buyer_id = ?", (buyer_id,)).rowcount
            conn.execute(
                """
                UPDATE sessions
                SET state = ?, handoff_reason = '', unread_count = 0, updated_at = ?
                WHERE buyer_id = ?
                """,
                (STATE_AI_ACTIVE, ts, buyer_id),
            )
            row = conn.execute("SELECT * FROM sessions WHERE buyer_id = ?", (buyer_id,)).fetchone()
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
        msg_id: str = "",
        latency_ms: float = 0.0,
        channel: str = "web_sim",
    ) -> dict[str, Any]:
        self.ensure_session(buyer_id, channel=channel)
        ts = now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (buyer_id, role, content, tool_calls_json, msg_id, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    buyer_id,
                    role,
                    content,
                    json.dumps(tool_calls or [], ensure_ascii=False),
                    msg_id,
                    latency_ms,
                    ts,
                ),
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE buyer_id = ?", (ts, buyer_id))
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
        item = dict(row)
        item["tool_calls"] = json.loads(item.pop("tool_calls_json") or "[]")
        return item

    def list_messages(self, buyer_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """返回该买家最新的 limit 条消息，并按时间正序排列（修复超过 limit 条后短期记忆停留在最早消息的 Bug）"""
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
            result.append(item)
        return result

    def create_approval(
        self,
        buyer_id: str,
        action_type: str,
        summary: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        ts = now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO approvals (buyer_id, action_type, summary, payload_json, status, created_at)
                VALUES (?, ?, ?, ?, 'PENDING', ?)
                """,
                (buyer_id, action_type, summary, json.dumps(payload, ensure_ascii=False), ts),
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

    def list_approvals(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM approvals WHERE status = ? ORDER BY id DESC LIMIT 50",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM approvals ORDER BY id DESC LIMIT 50").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["payload"] = json.loads(item.pop("payload_json"))
            out.append(item)
        return out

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

    def add_event(self, kind: str, source: str, detail: Any) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO events (kind, source, detail_json, created_at) VALUES (?, ?, ?, ?)",
                (kind, source, json.dumps(detail, ensure_ascii=False), now_iso()),
            )
            # 仅保留最近 200 条审计日志，避免本地数据库无限膨胀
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
