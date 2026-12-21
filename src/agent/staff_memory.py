from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from src.rag import EmbeddingProvider

ALLOWED_STAFF_MEMORY_CATEGORIES = (
    "preference",  # 老板操作习惯与回复口吻偏好
    "rule",        # 店铺运营规则 / 补库默认值 / 售后策略
    "decision",    # 重要经营决策与审核整改结论
    "note",        # 其他跨会话事实备忘
)

_SECRET_HINT_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_\-]{20,}|FEISHU_APP_SECRET\s*=|LLM_API_KEY\s*=|WECHAT_APP_SECRET\s*=)",
    flags=re.IGNORECASE,
)


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _tokenize_zh_en(text: str) -> list[str]:
    low = (text or "").lower()
    tokens: list[str] = []
    # ASCII 词元
    for m in re.finditer(r"[a-z0-9_]+", low):
        tokens.append(m.group(0))
    # 中文单字与 2-gram
    for seg in re.findall(r"[\u4e00-\u9fff]+", low):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            for i in range(len(seg) - 1):
                tokens.append(seg[i : i + 2])
    return tokens


def _cosine_dot(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def _l2_norm(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in vec))
    return vec if n <= 1e-12 else [v / n for v in vec]


def _bm25_scores(query: str, docs: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
    q_tokens = _tokenize_zh_en(query)
    if not q_tokens or not docs:
        return {}
    doc_tokens = [
        _tokenize_zh_en(f"{d.get('title', '')} {d.get('content', '')} {' '.join(d.get('tags') or [])}")
        for d in docs
    ]
    n_docs = len(docs)
    avgdl = sum(len(t) for t in doc_tokens) / max(1, n_docs)
    df: Counter[str] = Counter()
    for tks in doc_tokens:
        for t in set(tks):
            df[t] += 1

    scores: dict[int, float] = {}
    for d, tks in zip(docs, doc_tokens):
        if not tks:
            continue
        tf = Counter(tks)
        dl = len(tks)
        s = 0.0
        for qt in q_tokens:
            if qt not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            freq = tf[qt]
            denom = freq + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
            s += idf * (freq * (k1 + 1.0)) / max(1e-9, denom)
        if s > 0:
            scores[int(d["id"])] = s
    return scores


class StaffRagMemoryStore:
    """
    老板/管理员专属 RAG 长期记忆库（复用 memory_store.db 与现有嵌入服务）：
    - 支持偏好置顶（category='preference' 且 importance>=4 始终注入）；
    - 支持 Hybrid RRF（BM25 + 向量余弦相似度，k=60）语义召回；
    - 嵌入服务异常或未启用时自动降级纯 BM25，零阻塞。
    """

    MAX_TITLE_LEN = 80
    MAX_CONTENT_LEN = 1200

    def __init__(
        self,
        db_path: Path,
        *,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.db_path = db_path
        self.embedding_provider = embedding_provider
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
                CREATE TABLE IF NOT EXISTS staff_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    staff_id TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'note',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    importance INTEGER NOT NULL DEFAULT 3,
                    source TEXT NOT NULL DEFAULT 'manual',
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_recalled_at TEXT NOT NULL DEFAULT '',
                    recall_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_staff_mem_owner ON staff_memories(staff_id, updated_at);
                CREATE INDEX IF NOT EXISTS idx_staff_mem_cat ON staff_memories(staff_id, category, importance);

                CREATE TABLE IF NOT EXISTS staff_memory_vectors (
                    memory_id INTEGER PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
        except Exception:
            d["tags"] = []
        return d

    def _embed_and_cache(self, memory_id: int, title: str, content: str, content_hash: str) -> None:
        if self.embedding_provider is None:
            return
        try:
            vecs = self.embedding_provider.embed_documents([{"title": title, "text": content}])
            if vecs and vecs[0]:
                vec = _l2_norm([float(x) for x in vecs[0]])
                with self._conn() as conn:
                    conn.execute(
                        """
                        INSERT INTO staff_memory_vectors (memory_id, model_name, content_hash, vector_json, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(memory_id) DO UPDATE SET
                            model_name = excluded.model_name,
                            content_hash = excluded.content_hash,
                            vector_json = excluded.vector_json,
                            updated_at = excluded.updated_at
                        """,
                        (
                            memory_id,
                            self.embedding_provider.model_name,
                            content_hash,
                            json.dumps(vec),
                            _now_str(),
                        ),
                    )
        except Exception:
            # 向量缓存失败绝不阻塞业务写入，检索时自动回退 BM25
            return

    def save_memory(
        self,
        staff_id: str,
        *,
        category: str = "note",
        title: str,
        content: str,
        tags: list[str] | None = None,
        importance: int = 3,
        source: str = "manual",
    ) -> dict[str, Any] | None:
        sid = (staff_id or "admin").strip()
        cat = (category or "note").strip().lower()
        if cat not in ALLOWED_STAFF_MEMORY_CATEGORIES:
            cat = "note"
        t = (title or "").strip()[: self.MAX_TITLE_LEN]
        c = (content or "").strip()[: self.MAX_CONTENT_LEN]
        if not t or not c:
            return None
        if _SECRET_HINT_RE.search(c) or _SECRET_HINT_RE.search(t):
            return None

        imp = max(1, min(5, int(importance or 3)))
        clean_tags = [str(x).strip() for x in (tags or []) if str(x).strip()][:12]
        tags_json = json.dumps(clean_tags, ensure_ascii=False)
        chash = hashlib.sha256(f"{t}\n{c}\n{tags_json}".encode("utf-8")).hexdigest()[:24]
        now = _now_str()

        with self._conn() as conn:
            # 同标题或同哈希去重覆盖更新
            existing = conn.execute(
                "SELECT id FROM staff_memories WHERE staff_id = ? AND (title = ? OR content_hash = ?) LIMIT 1",
                (sid, t, chash),
            ).fetchone()
            if existing:
                mid = int(existing["id"])
                conn.execute(
                    """
                    UPDATE staff_memories
                    SET category = ?, title = ?, content = ?, tags_json = ?,
                        importance = ?, source = ?, content_hash = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (cat, t, c, tags_json, imp, source, chash, now, mid),
                )
            else:
                cur = conn.execute(
                    """
                    INSERT INTO staff_memories (staff_id, category, title, content, tags_json, importance, source, content_hash, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sid, cat, t, c, tags_json, imp, source, chash, now, now),
                )
                mid = int(cur.lastrowid or 0)
            row = conn.execute("SELECT * FROM staff_memories WHERE id = ?", (mid,)).fetchone()

        if row is None:
            return None
        self._embed_and_cache(mid, t, c, chash)
        return self._row_to_dict(row)

    def list_all(self, staff_id: str, *, category: str = "", limit: int = 30) -> list[dict[str, Any]]:
        sid = (staff_id or "admin").strip()
        lim = max(1, min(100, int(limit or 30)))
        with self._conn() as conn:
            if category and category in ALLOWED_STAFF_MEMORY_CATEGORIES:
                rows = conn.execute(
                    "SELECT * FROM staff_memories WHERE staff_id = ? AND category = ? ORDER BY importance DESC, updated_at DESC LIMIT ?",
                    (sid, category, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM staff_memories WHERE staff_id = ? ORDER BY importance DESC, updated_at DESC LIMIT ?",
                    (sid, lim),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list_pinned_preferences(self, staff_id: str, *, limit: int = 5) -> list[dict[str, Any]]:
        sid = (staff_id or "admin").strip()
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM staff_memories
                WHERE staff_id = ? AND category IN ('preference', 'rule') AND importance >= 4
                ORDER BY importance DESC, updated_at DESC LIMIT ?
                """,
                (sid, max(1, min(10, limit))),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def delete_memory(self, staff_id: str, memory_id: int) -> bool:
        sid = (staff_id or "admin").strip()
        mid = int(memory_id)
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM staff_memories WHERE id = ? AND staff_id = ?",
                (mid, sid),
            )
            conn.execute("DELETE FROM staff_memory_vectors WHERE memory_id = ?", (mid,))
        return cur.rowcount > 0

    def search(self, staff_id: str, query: str, *, top_k: int = 6) -> list[dict[str, Any]]:
        sid = (staff_id or "admin").strip()
        docs = self.list_all(sid, limit=120)
        if not docs:
            return []
        q = (query or "").strip()
        if not q:
            return docs[:top_k]

        bm25_map = _bm25_scores(q, docs)
        bm25_rank = [mid for mid, _ in sorted(bm25_map.items(), key=lambda kv: kv[1], reverse=True)]

        vec_rank: list[int] = []
        mode = "bm25"
        if self.embedding_provider is not None:
            try:
                q_vec = _l2_norm([float(x) for x in self.embedding_provider.embed_query(q)])
                with self._conn() as conn:
                    vec_rows = conn.execute(
                        "SELECT memory_id, model_name, content_hash, vector_json FROM staff_memory_vectors WHERE model_name = ?",
                        (self.embedding_provider.model_name,),
                    ).fetchall()
                vec_map = {int(r["memory_id"]): r for r in vec_rows}
                scored: list[tuple[int, float]] = []
                for d in docs:
                    mid = int(d["id"])
                    vr = vec_map.get(mid)
                    if not vr or vr["content_hash"] != d["content_hash"]:
                        continue
                    v = json.loads(vr["vector_json"])
                    sim = _cosine_dot(q_vec, v)
                    if sim > 0.15:
                        scored.append((mid, sim))
                if scored:
                    mode = f"hybrid_rrf({self.embedding_provider.model_name})"
                    vec_rank = [mid for mid, _ in sorted(scored, key=lambda kv: kv[1], reverse=True)]
            except Exception:
                mode = "bm25"

        rrf_k = 60.0
        rrf_scores: dict[int, float] = {}
        for idx, mid in enumerate(bm25_rank):
            rrf_scores[mid] = rrf_scores.get(mid, 0.0) + 1.0 / (rrf_k + idx + 1.0)
        for idx, mid in enumerate(vec_rank):
            rrf_scores[mid] = rrf_scores.get(mid, 0.0) + 1.0 / (rrf_k + idx + 1.0)

        docs_by_id = {int(d["id"]): d for d in docs}
        if not rrf_scores:
            return []

        ranked_ids = sorted(
            rrf_scores.keys(),
            key=lambda mid: (rrf_scores[mid] + 0.002 * int(docs_by_id[mid].get("importance", 3))),
            reverse=True,
        )[: max(1, top_k)]

        results: list[dict[str, Any]] = []
        now = _now_str()
        with self._conn() as conn:
            for mid in ranked_ids:
                item = dict(docs_by_id[mid])
                item["score"] = round(rrf_scores[mid], 5)
                item["retrieval"] = mode
                results.append(item)
                conn.execute(
                    "UPDATE staff_memories SET last_recalled_at = ?, recall_count = recall_count + 1 WHERE id = ?",
                    (now, mid),
                )
        return results

    @staticmethod
    def format_for_prompt(recalled: list[dict[str, Any]], pinned: list[dict[str, Any]]) -> str:
        seen: set[int] = set()
        merged: list[dict[str, Any]] = []
        for m in list(pinned or []) + list(recalled or []):
            mid = int(m.get("id", 0) or 0)
            if mid and mid in seen:
                continue
            if mid:
                seen.add(mid)
            merged.append(m)
        if not merged:
            return ""
        lines = ["【老板长期记忆与偏好（RAG 检索 + 高优偏好置顶，冲突时以本轮指令为准）】"]
        for m in merged[:10]:
            cat = m.get("category", "note")
            imp = m.get("importance", 3)
            lines.append(f"- [#{m.get('id')}][{cat}/P{imp}] **{m.get('title')}**：{m.get('content')}")
        return "\n".join(lines)
