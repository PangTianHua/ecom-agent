import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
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

                CREATE TABLE IF NOT EXISTS service_bookings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    buyer_id TEXT NOT NULL,
                    service_type TEXT NOT NULL DEFAULT '开荒保洁',
                    house_area TEXT DEFAULT '',
                    house_type TEXT DEFAULT '',
                    district TEXT DEFAULT '',
                    preferred_time TEXT DEFAULT '',
                    special_notes TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'DRAFT',
                    staff_quote TEXT DEFAULT '',
                    staff_note TEXT DEFAULT '',
                    source_msg_id INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_bookings_buyer_status ON service_bookings(buyer_id, status, id);

                CREATE TABLE IF NOT EXISTS kv_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feishu_msg_links (
                    feishu_msg_id TEXT PRIMARY KEY,
                    buyer_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sku_costs (
                    product_id TEXT NOT NULL,
                    sku_id TEXT NOT NULL DEFAULT '',
                    cost_yuan REAL NOT NULL,
                    min_margin_pct REAL NOT NULL DEFAULT 15.0,
                    note TEXT DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (product_id, sku_id)
                );

                CREATE TABLE IF NOT EXISTS product_audit_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    status INTEGER DEFAULT 0,
                    reason TEXT DEFAULT '',
                    failed_items_json TEXT DEFAULT '[]',
                    raw_audit_info_json TEXT DEFAULT '{}',
                    fix_hint TEXT DEFAULT '',
                    remediated INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_product_audit_pid_id ON product_audit_records(product_id, id DESC);

                CREATE TABLE IF NOT EXISTS feishu_ops_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    feishu_msg_id TEXT DEFAULT '',
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    extra_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_feishu_ops_alerts_mid ON feishu_ops_alerts(feishu_msg_id);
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

    # ---------------- 持久化配置项 (如飞书绑定 open_id) ----------------

    def get_setting(self, key: str, default: str = "") -> str:
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM kv_settings WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        ts = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO kv_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, ts),
            )

    def link_feishu_message(self, feishu_msg_id: str, buyer_id: str) -> None:
        mid = (feishu_msg_id or "").strip()
        bid = (buyer_id or "").strip()
        if not mid or not bid:
            return
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO feishu_msg_links (feishu_msg_id, buyer_id, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(feishu_msg_id) DO UPDATE SET buyer_id = excluded.buyer_id, created_at = excluded.created_at
                """,
                (mid, bid, now_iso()),
            )
            conn.execute(
                "DELETE FROM feishu_msg_links WHERE rowid NOT IN (SELECT rowid FROM feishu_msg_links ORDER BY rowid DESC LIMIT 500)"
            )

    def resolve_feishu_message_buyer(self, feishu_msg_id: str) -> str:
        mid = (feishu_msg_id or "").strip()
        if not mid:
            return ""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT buyer_id FROM feishu_msg_links WHERE feishu_msg_id = ?",
                (mid,),
            ).fetchone()
        return str(row["buyer_id"]) if row else ""

    def find_buyer_by_query(self, query: str) -> dict[str, Any] | None:
        """按客户备注名或 buyer_id 精确/模糊匹配会话（优先命中人工接管态）"""
        q = (query or "").strip()
        if not q:
            return None
        sessions = self.list_sessions()
        # 按优先级排序：人工接管 > 待审批 > 最近活跃
        sessions.sort(
            key=lambda s: (
                0 if s.get("state") == STATE_HUMAN_HANDOFF else (1 if s.get("state") == STATE_WAITING_APPROVAL else 2),
            )
        )
        q_low = q.lower()
        for s in sessions:
            if (s.get("remark") or "").strip().lower() == q_low or (s.get("buyer_id") or "").lower() == q_low:
                return s
        for s in sessions:
            rem = (s.get("remark") or "").strip().lower()
            bid = (s.get("buyer_id") or "").lower()
            if (rem and q_low in rem) or bid.startswith(q_low) or bid.endswith(q_low):
                return s
        return None

    # ---------------- 结构化上门预约 / 定制报价工单 ----------------

    def get_active_draft_booking(self, buyer_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM service_bookings WHERE buyer_id = ? AND status = 'DRAFT' ORDER BY id DESC LIMIT 1",
                (buyer_id,),
            ).fetchone()
        return dict(row) if row else None

    def upsert_booking_draft(
        self,
        buyer_id: str,
        fields: dict[str, Any],
        *,
        source_msg_id: int = 0,
    ) -> dict[str, Any]:
        """将多轮对话中抽取的客观服务需求自动增量合并进买家的待确认预约草稿单"""
        ts = now_iso()
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT * FROM service_bookings WHERE buyer_id = ? AND status = 'DRAFT' ORDER BY id DESC LIMIT 1",
                (buyer_id,),
            ).fetchone()
            if existing:
                cur = dict(existing)
                merged_notes_parts: list[str] = []
                for raw in (cur.get("special_notes") or "", str(fields.get("special_notes") or "")):
                    for tok in raw.split("、"):
                        t = tok.strip()
                        if t and t not in merged_notes_parts:
                            merged_notes_parts.append(t)
                new_vals = {
                    "service_type": str(fields.get("service_type") or cur["service_type"] or "开荒保洁")[:40],
                    "house_area": str(fields.get("house_area") or cur["house_area"] or "")[:32],
                    "house_type": str(fields.get("house_type") or cur["house_type"] or "")[:32],
                    "district": str(fields.get("district") or cur["district"] or "")[:32],
                    "preferred_time": str(fields.get("preferred_time") or cur["preferred_time"] or "")[:40],
                    "special_notes": "、".join(merged_notes_parts)[:160],
                    "source_msg_id": int(source_msg_id or cur.get("source_msg_id") or 0),
                }
                conn.execute(
                    """
                    UPDATE service_bookings
                    SET service_type = ?, house_area = ?, house_type = ?, district = ?,
                        preferred_time = ?, special_notes = ?, source_msg_id = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_vals["service_type"],
                        new_vals["house_area"],
                        new_vals["house_type"],
                        new_vals["district"],
                        new_vals["preferred_time"],
                        new_vals["special_notes"],
                        new_vals["source_msg_id"],
                        ts,
                        cur["id"],
                    ),
                )
                row = conn.execute("SELECT * FROM service_bookings WHERE id = ?", (cur["id"],)).fetchone()
                return dict(row)

            cur_ins = conn.execute(
                """
                INSERT INTO service_bookings (
                    buyer_id, service_type, house_area, house_type, district,
                    preferred_time, special_notes, status, staff_quote, staff_note,
                    source_msg_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'DRAFT', '', '', ?, ?, ?)
                """,
                (
                    buyer_id,
                    str(fields.get("service_type") or "开荒保洁")[:40],
                    str(fields.get("house_area") or "")[:32],
                    str(fields.get("house_type") or "")[:32],
                    str(fields.get("district") or "")[:32],
                    str(fields.get("preferred_time") or "")[:40],
                    str(fields.get("special_notes") or "")[:160],
                    int(source_msg_id or 0),
                    ts,
                    ts,
                ),
            )
            row = conn.execute("SELECT * FROM service_bookings WHERE id = ?", (cur_ins.lastrowid,)).fetchone()
            return dict(row)

    def get_booking(self, booking_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT b.*, COALESCE(s.remark, '') AS buyer_remark
                FROM service_bookings b
                LEFT JOIN sessions s ON s.buyer_id = b.buyer_id
                WHERE b.id = ?
                """,
                (booking_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_bookings(
        self,
        *,
        status: str | None = None,
        buyer_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("b.status = ?")
            params.append(status)
        if buyer_id:
            clauses.append("b.buyer_id = ?")
            params.append(buyer_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._conn() as conn:
            rows = conn.execute(
                f"""
                SELECT b.*, COALESCE(s.remark, '') AS buyer_remark
                FROM service_bookings b
                LEFT JOIN sessions s ON s.buyer_id = b.buyer_id
                {where}
                ORDER BY CASE WHEN b.status = 'DRAFT' THEN 0 WHEN b.status = 'CONFIRMED' THEN 1 ELSE 2 END, b.updated_at DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_booking(
        self,
        booking_id: int,
        *,
        status: str | None = None,
        service_type: str | None = None,
        house_area: str | None = None,
        house_type: str | None = None,
        district: str | None = None,
        preferred_time: str | None = None,
        special_notes: str | None = None,
        staff_quote: str | None = None,
        staff_note: str | None = None,
    ) -> dict[str, Any] | None:
        allowed_status = {"DRAFT", "CONFIRMED", "COMPLETED", "CANCELLED"}
        updates: list[str] = []
        params: list[Any] = []
        mapping = {
            "service_type": (service_type, 40),
            "house_area": (house_area, 32),
            "house_type": (house_type, 32),
            "district": (district, 32),
            "preferred_time": (preferred_time, 40),
            "special_notes": (special_notes, 160),
            "staff_quote": (staff_quote, 64),
            "staff_note": (staff_note, 200),
        }
        if status is not None:
            st_upper = status.strip().upper()
            if st_upper not in allowed_status:
                raise ValueError(f"非法预约单状态: {status}")
            updates.append("status = ?")
            params.append(st_upper)
        for col, (val, max_len) in mapping.items():
            if val is not None:
                updates.append(f"{col} = ?")
                params.append(str(val).strip()[:max_len])
        if not updates:
            return self.get_booking(booking_id)
        updates.append("updated_at = ?")
        params.append(now_iso())
        params.append(booking_id)
        with self._conn() as conn:
            cur = conn.execute(f"UPDATE service_bookings SET {', '.join(updates)} WHERE id = ?", tuple(params))
            if cur.rowcount == 0:
                return None
        return self.get_booking(booking_id)

    # ---------------- 运营数据看板统计 ----------------

    def get_analytics_summary(self, days: int = 7) -> dict[str, Any]:
        with self._conn() as conn:
            session_rows = conn.execute("SELECT buyer_id, state, handoff_reason FROM sessions").fetchall()
            msg_rows = conn.execute(
                "SELECT buyer_id, role, latency_ms, tool_calls_json FROM messages"
            ).fetchall()
            usage_rows = conn.execute(
                "SELECT day, prompt_tokens, completion_tokens, total_tokens, requests FROM daily_usage ORDER BY day DESC LIMIT ?",
                (max(1, min(days, 30)),),
            ).fetchall()
            approval_rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM approvals GROUP BY status").fetchall()
            booking_rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM service_bookings GROUP BY status").fetchall()

        total_sessions = len(session_rows)
        state_counts = {STATE_AI_ACTIVE: 0, STATE_HUMAN_HANDOFF: 0, STATE_WAITING_APPROVAL: 0}
        handoff_reason_counts: dict[str, int] = {}
        for s in session_rows:
            st = s["state"]
            state_counts[st] = state_counts.get(st, 0) + 1
            if st == STATE_HUMAN_HANDOFF and s["handoff_reason"]:
                r_key = str(s["handoff_reason"])[:40]
                handoff_reason_counts[r_key] = handoff_reason_counts.get(r_key, 0) + 1

        msg_counts = {"buyer": 0, "ai": 0, "human_staff": 0}
        buyers_with_ai: set[str] = set()
        buyers_with_staff: set[str] = set()
        latencies: list[float] = []
        tool_stats: dict[str, dict[str, Any]] = {}

        for m in msg_rows:
            role = m["role"]
            msg_counts[role] = msg_counts.get(role, 0) + 1
            if role == "ai":
                buyers_with_ai.add(m["buyer_id"])
                lat = float(m["latency_ms"] or 0.0)
                if lat > 0:
                    latencies.append(lat)
                try:
                    tcs = json.loads(m["tool_calls_json"] or "[]")
                except Exception:
                    tcs = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    tname = str(tc.get("tool") or "unknown")
                    entry = tool_stats.setdefault(tname, {"tool": tname, "calls": 0, "total_ms": 0.0, "errors": 0})
                    entry["calls"] += 1
                    entry["total_ms"] += float(tc.get("duration_ms") or 0.0)
                    if str(tc.get("status") or "ok") != "ok":
                        entry["errors"] += 1
            elif role == "human_staff":
                buyers_with_staff.add(m["buyer_id"])

        # AI 独立解决率：有 AI 参与回复且既未处于人工接管也未由人工补发的会话占比
        handed_buyers = {s["buyer_id"] for s in session_rows if s["state"] == STATE_HUMAN_HANDOFF} | buyers_with_staff
        ai_resolved_sessions = len(buyers_with_ai - handed_buyers)
        denom = max(total_sessions, 1)
        ai_resolved_rate = round(ai_resolved_sessions / denom * 100, 1) if total_sessions else 0.0
        handoff_rate = round(state_counts[STATE_HUMAN_HANDOFF] / denom * 100, 1) if total_sessions else 0.0

        latencies.sort()
        if latencies:
            p50 = round(latencies[int((len(latencies) - 1) * 0.5)], 1)
            p95 = round(latencies[int((len(latencies) - 1) * 0.95)], 1)
            avg_ms = round(sum(latencies) / len(latencies), 1)
        else:
            p50 = p95 = avg_ms = 0.0

        tools_top = sorted(
            [
                {
                    "tool": v["tool"],
                    "calls": v["calls"],
                    "avg_ms": round(v["total_ms"] / max(v["calls"], 1), 1),
                    "errors": v["errors"],
                }
                for v in tool_stats.values()
            ],
            key=lambda x: x["calls"],
            reverse=True,
        )[:10]

        daily_series = [dict(r) for r in reversed(usage_rows)]
        approvals_map = {r["status"]: r["cnt"] for r in approval_rows}
        bookings_map = {r["status"]: r["cnt"] for r in booking_rows}

        return {
            "sessions": {
                "total": total_sessions,
                "ai_active": state_counts[STATE_AI_ACTIVE],
                "human_handoff": state_counts[STATE_HUMAN_HANDOFF],
                "waiting_approval": state_counts[STATE_WAITING_APPROVAL],
                "ai_resolved_sessions": ai_resolved_sessions,
                "ai_resolved_rate": ai_resolved_rate,
                "handoff_rate": handoff_rate,
            },
            "messages": {
                "total": sum(msg_counts.values()),
                **msg_counts,
            },
            "latency": {
                "samples": len(latencies),
                "avg_ms": avg_ms,
                "p50_ms": p50,
                "p95_ms": p95,
            },
            "tools_top": tools_top,
            "handoff_reasons": [
                {"reason": k, "count": v}
                for k, v in sorted(handoff_reason_counts.items(), key=lambda x: x[1], reverse=True)[:8]
            ],
            "daily_usage_series": daily_series,
            "approvals": {
                "PENDING": approvals_map.get("PENDING", 0),
                "APPROVED": approvals_map.get("APPROVED", 0),
                "REJECTED": approvals_map.get("REJECTED", 0),
                "ESCALATED": approvals_map.get("ESCALATED", 0),
                "FAILED": approvals_map.get("FAILED", 0),
            },
            "bookings": {
                "DRAFT": bookings_map.get("DRAFT", 0),
                "CONFIRMED": bookings_map.get("CONFIRMED", 0),
                "COMPLETED": bookings_map.get("COMPLETED", 0),
                "CANCELLED": bookings_map.get("CANCELLED", 0),
            },
        }

    # ---------------- SKU 成本与最低毛利底线表 ----------------

    def upsert_sku_cost(
        self,
        product_id: str,
        cost_yuan: float,
        *,
        sku_id: str = "",
        min_margin_pct: float = 15.0,
        note: str = "",
    ) -> dict[str, Any]:
        pid = str(product_id or "").strip()
        sid = str(sku_id or "").strip()
        cost = float(cost_yuan)
        margin = float(min_margin_pct)
        if not pid:
            raise ValueError("product_id 不能为空")
        if cost < 0:
            raise ValueError("cost_yuan 不能为负数")
        if not (0.0 <= margin < 99.0):
            raise ValueError("min_margin_pct 必须在 [0, 99) 范围内")
        ts = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO sku_costs (product_id, sku_id, cost_yuan, min_margin_pct, note, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_id, sku_id) DO UPDATE SET
                    cost_yuan = excluded.cost_yuan,
                    min_margin_pct = excluded.min_margin_pct,
                    note = excluded.note,
                    updated_at = excluded.updated_at
                """,
                (pid, sid, round(cost, 2), round(margin, 2), str(note or "").strip()[:200], ts),
            )
            row = conn.execute(
                "SELECT * FROM sku_costs WHERE product_id = ? AND sku_id = ?",
                (pid, sid),
            ).fetchone()
        return dict(row)

    def get_sku_cost(self, product_id: str, sku_id: str = "") -> dict[str, Any] | None:
        pid = str(product_id or "").strip()
        sid = str(sku_id or "").strip()
        if not pid:
            return None
        with self._conn() as conn:
            if sid:
                row = conn.execute(
                    "SELECT * FROM sku_costs WHERE product_id = ? AND sku_id = ?",
                    (pid, sid),
                ).fetchone()
                if row:
                    return dict(row)
            row = conn.execute(
                "SELECT * FROM sku_costs WHERE product_id = ? AND sku_id = ''",
                (pid,),
            ).fetchone()
            return dict(row) if row else None

    def list_sku_costs(self, product_id: str = "") -> list[dict[str, Any]]:
        pid = str(product_id or "").strip()
        with self._conn() as conn:
            if pid:
                rows = conn.execute(
                    "SELECT * FROM sku_costs WHERE product_id = ? ORDER BY sku_id ASC",
                    (pid,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sku_costs ORDER BY updated_at DESC, product_id ASC"
                ).fetchall()
            return [dict(r) for r in rows]

    def delete_sku_cost(self, product_id: str, sku_id: str = "") -> bool:
        pid = str(product_id or "").strip()
        sid = str(sku_id or "").strip()
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM sku_costs WHERE product_id = ? AND sku_id = ?",
                (pid, sid),
            )
            return cur.rowcount > 0

    # ---------------- 商品审核与违规台账 (v1.0.1) ----------------

    def add_product_audit_record(
        self,
        product_id: str,
        event_type: str,
        *,
        status: int = 0,
        reason: str = "",
        failed_items: list[dict[str, Any]] | None = None,
        raw_audit_info: dict[str, Any] | None = None,
        fix_hint: str = "",
        remediated: bool = False,
    ) -> dict[str, Any]:
        pid = str(product_id or "").strip()
        ts = now_iso()
        failed_json = json.dumps(failed_items or [], ensure_ascii=False)
        raw_json = json.dumps(raw_audit_info or {}, ensure_ascii=False)
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO product_audit_records (
                    product_id, event_type, status, reason,
                    failed_items_json, raw_audit_info_json, fix_hint, remediated, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    str(event_type or "product_spu_audit"),
                    int(status or 0),
                    str(reason or "").strip(),
                    failed_json,
                    raw_json,
                    str(fix_hint or "").strip(),
                    1 if remediated else 0,
                    ts,
                ),
            )
            row = conn.execute("SELECT * FROM product_audit_records WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._format_product_audit_row(dict(row)) if row else {}

    @staticmethod
    def _format_product_audit_row(item: dict[str, Any]) -> dict[str, Any]:
        try:
            item["failed_items"] = json.loads(item.pop("failed_items_json", "[]") or "[]")
        except Exception:
            item["failed_items"] = []
        try:
            item["raw_audit_info"] = json.loads(item.pop("raw_audit_info_json", "{}") or "{}")
        except Exception:
            item["raw_audit_info"] = {}
        item["remediated"] = bool(item.get("remediated"))
        return item

    def list_product_audit_records(self, product_id: str = "", limit: int = 20) -> list[dict[str, Any]]:
        pid = str(product_id or "").strip()
        lim = max(1, min(int(limit or 20), 200))
        with self._conn() as conn:
            if pid:
                rows = conn.execute(
                    "SELECT * FROM product_audit_records WHERE product_id = ? ORDER BY id DESC LIMIT ?",
                    (pid, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM product_audit_records ORDER BY id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
        return [self._format_product_audit_row(dict(r)) for r in rows]

    def mark_product_audit_remediated(self, product_id: str) -> int:
        pid = str(product_id or "").strip()
        if not pid:
            return 0
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE product_audit_records SET remediated = 1 WHERE product_id = ? AND remediated = 0",
                (pid,),
            )
            return int(cur.rowcount or 0)

    # ---------------- 飞书运营预警卡片台账 (v1.0.2) ----------------

    @staticmethod
    def _format_feishu_ops_alert_row(item: dict[str, Any]) -> dict[str, Any]:
        try:
            item["extra"] = json.loads(item.pop("extra_json", "{}") or "{}")
        except Exception:
            item["extra"] = {}
        return item

    def add_feishu_ops_alert(
        self,
        feishu_msg_id: str,
        kind: str,
        title: str,
        body: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = now_iso()
        mid = str(feishu_msg_id or "").strip()
        extra_json = json.dumps(extra or {}, ensure_ascii=False)
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO feishu_ops_alerts (feishu_msg_id, kind, title, body, extra_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (mid, str(kind or "ops_alert"), str(title or ""), str(body or ""), extra_json, ts),
            )
            conn.execute(
                "DELETE FROM feishu_ops_alerts WHERE id NOT IN (SELECT id FROM feishu_ops_alerts ORDER BY id DESC LIMIT 100)"
            )
            row = conn.execute("SELECT * FROM feishu_ops_alerts WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._format_feishu_ops_alert_row(dict(row)) if row else {}

    def get_feishu_ops_alert_by_msg_id(self, feishu_msg_id: str) -> dict[str, Any] | None:
        mid = str(feishu_msg_id or "").strip()
        if not mid:
            return None
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM feishu_ops_alerts WHERE feishu_msg_id = ? ORDER BY id DESC LIMIT 1",
                (mid,),
            ).fetchone()
        return self._format_feishu_ops_alert_row(dict(row)) if row else None

    def list_recent_feishu_ops_alerts(self, limit: int = 5, max_age_hours: float = 24.0) -> list[dict[str, Any]]:
        lim = max(1, min(int(limit or 5), 50))
        cutoff = (datetime.now() - timedelta(hours=max(0.1, float(max_age_hours)))).strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM feishu_ops_alerts WHERE created_at >= ? ORDER BY id DESC LIMIT ?",
                (cutoff, lim),
            ).fetchall()
        return [self._format_feishu_ops_alert_row(dict(r)) for r in rows]
