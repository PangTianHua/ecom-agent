from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import httpx


class EmbeddingProvider(ABC):
    """
    向量嵌入模型扩展接口（内置本地 OpenAI 兼容服务 OpenAICompatibleEmbeddingProvider 与 Google Gemini 实现）。
    与现有 BM25 词法召回做 RRF 混合检索（Hybrid RAG），网络异常自动无感降级纯 BM25。
    """

    requires_quota_guard: bool = True

    @property
    @abstractmethod
    def model_name(self) -> str:
        """返回嵌入模型 + 维度命名空间标识（用于本地向量缓存隔离）"""

    @abstractmethod
    def embed_documents(self, docs: list[dict[str, str]]) -> list[list[float]]:
        """批量编码知识库文档，每项含 title 与 text"""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """编码单条用户查询"""


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def _dot(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class GeminiEmbeddingProvider(EmbeddingProvider):
    """
    Google Gemini 在线文本嵌入模型（基于官方 REST v1beta，零额外重型 SDK 依赖）：
    - 默认模型：gemini-embedding-2（8,192 tokens，支持 MRL outputDimensionality=768 降维并自动归一化，使用官方文本指令前缀）
    - 兼容模型：gemini-embedding-001（2,048 tokens，原生 taskType + 手动 L2 归一化）
    - 支持中国大陆显式代理配置（GEMINI_PROXY_URL）与短超时防阻塞（默认 6 秒）
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-2",
        output_dimensionality: int = 768,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        proxy_url: str = "",
        timeout_s: float = 6.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip().removeprefix("models/")
        self.output_dimensionality = int(output_dimensionality or 768)
        self.base_url = base_url.strip().rstrip("/")
        self.proxy_url = proxy_url.strip()
        self.timeout_s = timeout_s

    @property
    def is_v2(self) -> bool:
        return "embedding-2" in self.model

    @property
    def model_name(self) -> str:
        return f"{self.model}:{self.output_dimensionality}"

    def _client_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"timeout": self.timeout_s}
        if self.proxy_url:
            kwargs["proxy"] = self.proxy_url
        return kwargs

    def _build_single_request(self, text: str, *, is_query: bool, title: str = "") -> dict[str, Any]:
        if self.is_v2:
            # gemini-embedding-2 不支持 taskType 参数，官方推荐文本指令前缀
            if is_query:
                formatted = f"task: search result | query: {text}"
            else:
                formatted = f"task: search result | title: {title or 'none'} | text: {text}"
            payload: dict[str, Any] = {
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": formatted}]},
                "outputDimensionality": self.output_dimensionality,
            }
            return payload

        # gemini-embedding-001 原生支持 taskType 与 title
        payload = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
            "taskType": "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT",
            "outputDimensionality": self.output_dimensionality,
        }
        if not is_query and title:
            payload["title"] = title
        return payload

    def embed_query(self, text: str) -> list[float]:
        url = f"{self.base_url}/models/{self.model}:embedContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = self._build_single_request(text, is_query=True)
        with httpx.Client(**self._client_kwargs()) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        values = (data.get("embedding") or {}).get("values") or []
        return _l2_normalize([float(x) for x in values])

    def embed_documents(self, docs: list[dict[str, str]]) -> list[list[float]]:
        if not docs:
            return []
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        all_vectors: list[list[float]] = []
        # Gemini 批量接口单次上限 100 条
        batch_url = f"{self.base_url}/models/{self.model}:batchEmbedContents"
        with httpx.Client(**self._client_kwargs()) as client:
            for start in range(0, len(docs), 100):
                chunk = docs[start : start + 100]
                requests_list = [
                    self._build_single_request(d.get("text", ""), is_query=False, title=d.get("title", ""))
                    for d in chunk
                ]
                resp = client.post(batch_url, headers=headers, json={"requests": requests_list})
                resp.raise_for_status()
                data = resp.json()
                embeddings = data.get("embeddings") or []
                for emb in embeddings:
                    vals = emb.get("values") or []
                    all_vectors.append(_l2_normalize([float(x) for x in vals]))
        return all_vectors


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """
    本地/局域网自托管 OpenAI 兼容 `/v1/embeddings` 嵌入模型客户端（零额度费用）：
    - 适配 `services/embed_server`（Qwen3-Embedding-0.6B / gte-multilingual-base / bge-base-zh-v1.5 ONNX），
      亦兼容 llama-server / Ollama / vLLM 等标准 OpenAI `/v1/embeddings` 接口；
    - 通过标准 HTTP 头 `X-Input-Type: query|document` 区分查询/入库模式，兼容所有严格校验 JSON 字段的 OpenAI 端点；
    - `requires_quota_guard = False`：本地推理不受云端免费层日额度熔断限制。
    """

    requires_quota_guard: bool = False

    def __init__(
        self,
        *,
        base_url: str,
        model: str = "Qwen3-Embedding-0.6B",
        output_dimensionality: int = 512,
        api_key: str = "",
        timeout_s: float = 3.0,
        batch_size: int = 8,
    ) -> None:
        raw_base = base_url.strip().rstrip("/")
        if raw_base and not raw_base.endswith("/v1") and not raw_base.endswith("/embeddings"):
            raw_base = f"{raw_base}/v1"
        self.base_url = raw_base
        self.model = model.strip() or "Qwen3-Embedding-0.6B"
        self.output_dimensionality = max(0, int(output_dimensionality or 0))
        self.api_key = api_key.strip()
        self.timeout_s = max(1.0, float(timeout_s))
        self.batch_size = max(1, int(batch_size))

    @property
    def model_name(self) -> str:
        if self.output_dimensionality > 0:
            return f"local:{self.model}:{self.output_dimensionality}"
        return f"local:{self.model}"

    @property
    def _embeddings_url(self) -> str:
        if self.base_url.endswith("/embeddings"):
            return self.base_url
        return f"{self.base_url}/embeddings"

    def _headers(self, *, input_type: str) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-Input-Type": input_type,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post_embeddings(self, inputs: str | list[str], *, input_type: str, timeout_s: float) -> list[list[float]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "input": inputs,
        }
        if self.output_dimensionality > 0:
            payload["dimensions"] = self.output_dimensionality
        expected_count = 1 if isinstance(inputs, str) else len(inputs)
        # trust_env=False 防止本地/局域网回环请求被系统代理（如 Clash/Surge）误拦截
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            resp = client.post(
                self._embeddings_url,
                headers=self._headers(input_type=input_type),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        items = data.get("data") or []
        items_sorted = sorted(items, key=lambda x: int(x.get("index", 0)))
        vectors: list[list[float]] = []
        for item in items_sorted:
            emb = item.get("embedding") or []
            vec = [float(x) for x in emb]
            if self.output_dimensionality > 0 and len(vec) > self.output_dimensionality:
                vec = vec[: self.output_dimensionality]
            vectors.append(_l2_normalize(vec))
        if len(vectors) != expected_count:
            raise RuntimeError(f"Embedding count mismatch: expected {expected_count}, got {len(vectors)}")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vecs = self._post_embeddings(text, input_type="query", timeout_s=self.timeout_s)
        return vecs[0] if vecs else []

    def embed_documents(
        self,
        docs: list[dict[str, str]],
        *,
        timeout_override: float | None = None,
    ) -> list[list[float]]:
        if not docs:
            return []
        doc_timeout = float(timeout_override) if timeout_override is not None else max(self.timeout_s * 6.0, 25.0)
        all_vectors: list[list[float]] = []
        for start in range(0, len(docs), self.batch_size):
            chunk = docs[start : start + self.batch_size]
            texts = [
                f"{d.get('title', '').strip()}\n{d.get('text', '').strip()}".strip()
                if d.get("title")
                else str(d.get("text", "")).strip()
                for d in chunk
            ]
            all_vectors.extend(self._post_embeddings(texts, input_type="document", timeout_s=doc_timeout))
        return all_vectors


DEFAULT_KNOWLEDGE_DOCS: list[dict[str, Any]] = [
    {
        "id": "policy_return",
        "title": "退换货与七天无理由政策",
        "category": "售后政策",
        "tags": ["退货", "换货", "七天无理由", "运费险", "退换"],
        "content": (
            "本店实物商品支持签收后 7 天无理由退换货（需保持商品完好、不影响二次销售），下单默认赠送运费险。"
            "上门服务类商品在未核销/未上门服务前随时支持全额退款；已上门开始服务后如对效果有异议，请联系人工客服核实处理。"
        ),
    },
    {
        "id": "policy_refund",
        "title": "退款流程与到账时效",
        "category": "售后政策",
        "tags": ["退款", "仅退款", "到账", "多久", "原路退回"],
        "content": (
            "买家可在微信小店订单详情页点击「申请售后」提交退款。未发货/未核销订单通常审核通过后立即原路退回；"
            "单笔金额超过 ¥100 的退款申请需经值班人工审核确认，审核通过后 1-3 个工作日内原路退回微信零钱或银行卡。"
        ),
    },
    {
        "id": "policy_shipping",
        "title": "发货时间与物流配送",
        "category": "物流发货",
        "tags": ["发货", "快递", "物流", "多久发", "顺丰", "包邮"],
        "content": (
            "实物商品每日 16:00 前下单当天发出，16:00 后次日发出，默认合作快递发货（全国大部分地区包邮，偏远地区以页面运费为准）。"
            "若订单尚未揽收，可联系客服尝试拦截修改地址或取消订单。"
        ),
    },
    {
        "id": "policy_service_booking",
        "title": "家政保洁与上门服务预约说明",
        "category": "服务说明",
        "tags": ["保洁", "开荒", "擦玻璃", "地毯清洗", "预约", "上门", "服务范围", "报价", "每平"],
        "content": (
            "开荒保洁、擦玻璃、地毯清洗、二次精保等家政服务按小店页面实时标价（按次基础套餐计费，并非每平方米单价，不可用页面价直接乘以面积算总价）下单；下单后请提前至少 24 小时联系客服确认上门日期、地址及房屋面积。"
            "服务人员自带基础清洁工具与环保除垢清洁剂；大面积（如 80㎡ 以上或别墅）及深度除胶等附加项目均需上门前现场评估确认报价，客服不私下估算一口价。"
        ),
    },
    {
        "id": "policy_invoice",
        "title": "发票开具说明",
        "category": "发票财税",
        "tags": ["发票", "开票", "普票", "专票", "报销", "抬头"],
        "content": (
            "本店支持开具正规电子普通发票（个人或企业抬头均可）。订单确认收货后，可在微信小店订单页申请开票，"
            "或直接把抬头名称、税号及接收邮箱发给客服，我们将在 1-3 个工作日内发送至您的邮箱。"
        ),
    },
    {
        "id": "policy_price_safety",
        "title": "价格与交易安全规范",
        "category": "交易规范",
        "tags": ["改价", "便宜", "优惠", "折扣", "私下转账", "微信转账"],
        "content": (
            "所有商品价格均以微信小店页面实时标价及官方活动优惠为准，不支持客服私下改价或引导站外转账。"
            "如有大宗采购或长期合作定制需求，可为您转接人工客服评估报价。"
        ),
    },
]


def _tokenize_zh(text: str) -> list[str]:
    """零依赖中文轻量分词：保留英文/数字词 + 中文单字与 2-gram，兼顾召回率与精度"""
    cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", " ", text.lower()).strip()
    tokens: list[str] = []
    for part in cleaned.split():
        if re.fullmatch(r"[a-z0-9]+", part):
            tokens.append(part)
        else:
            chars = list(part)
            tokens.extend(chars)
            for i in range(len(chars) - 1):
                tokens.append(chars[i] + chars[i + 1])
    return tokens


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbedQuotaExceededError(RuntimeError):
    """触发嵌入 API 日级/分钟级硬额度熔断（禁止继续发外部请求，自动降级纯 BM25）"""


class _SqliteVectorCache:
    """本地持久化向量缓存 + 持久化日级调用硬额度台账（重启不重置计数，彻底防烧额度/信用卡）"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS doc_vectors (
                    doc_id TEXT NOT NULL,
                    model_ns TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (doc_id, model_ns)
                );
                CREATE TABLE IF NOT EXISTS query_vectors (
                    query_hash TEXT NOT NULL,
                    model_ns TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (query_hash, model_ns)
                );
                CREATE TABLE IF NOT EXISTS daily_embed_usage (
                    day TEXT PRIMARY KEY,
                    calls INTEGER NOT NULL DEFAULT 0,
                    chars INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                """
            )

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

    def get_doc_vectors(self, model_ns: str) -> dict[str, tuple[str, list[float]]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT doc_id, content_hash, vector_json FROM doc_vectors WHERE model_ns = ?",
                (model_ns,),
            ).fetchall()
        return {r["doc_id"]: (r["content_hash"], json.loads(r["vector_json"])) for r in rows}

    def put_doc_vector(self, doc_id: str, model_ns: str, content_hash: str, vector: list[float]) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO doc_vectors (doc_id, model_ns, content_hash, vector_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(doc_id, model_ns) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    vector_json = excluded.vector_json,
                    updated_at = excluded.updated_at
                """,
                (doc_id, model_ns, content_hash, json.dumps(vector), ts),
            )

    def delete_doc_vector(self, doc_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM doc_vectors WHERE doc_id = ?", (doc_id,))

    def get_query_vector(self, query_hash: str, model_ns: str) -> list[float] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT vector_json FROM query_vectors WHERE query_hash = ? AND model_ns = ?",
                (query_hash, model_ns),
            ).fetchone()
        return json.loads(row["vector_json"]) if row else None

    def put_query_vector(self, query_hash: str, model_ns: str, vector: list[float]) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO query_vectors (query_hash, model_ns, vector_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(query_hash, model_ns) DO UPDATE SET
                    vector_json = excluded.vector_json,
                    updated_at = excluded.updated_at
                """,
                (query_hash, model_ns, json.dumps(vector), ts),
            )
            # 最多保留最近 500 条高频 Query 缓存
            conn.execute(
                "DELETE FROM query_vectors WHERE rowid NOT IN (SELECT rowid FROM query_vectors ORDER BY updated_at DESC LIMIT 500)"
            )

    def get_daily_usage(self, day: str | None = None) -> dict[str, Any]:
        target_day = day or datetime.now().strftime("%Y-%m-%d")
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM daily_embed_usage WHERE day = ?", (target_day,)).fetchone()
        if not row:
            return {"day": target_day, "calls": 0, "chars": 0, "updated_at": ""}
        return dict(row)

    def record_embed_call(self, calls: int, chars: int) -> dict[str, Any]:
        day = datetime.now().strftime("%Y-%m-%d")
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO daily_embed_usage (day, calls, chars, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    calls = calls + excluded.calls,
                    chars = chars + excluded.chars,
                    updated_at = excluded.updated_at
                """,
                (day, int(calls), int(chars), ts),
            )
            row = conn.execute("SELECT * FROM daily_embed_usage WHERE day = ?", (day,)).fetchone()
        return dict(row) if row else {"day": day, "calls": calls, "chars": chars, "updated_at": ts}


class LocalKnowledgeRAG:
    """
    本地电商知识库混合检索引擎：
    - 未配置 EmbeddingProvider 时：纯 Python BM25 + 中文 2-gram + Tag 加权（<1ms，零依赖）
    - 配置 GeminiEmbeddingProvider 时：BM25 + Gemini Dense Vector 双路 RRF 融合（k=60, w_bm25=0.45, w_dense=0.55），
      配合 SQLite 本地文档/Query 向量缓存；跨境网络异常时自动无感降级纯 BM25，永不中断客服。
    """

    W_BM25 = 0.25
    W_DENSE = 0.75
    BM25_NORM_K = 6.0
    CIRCUIT_FAILURE_THRESHOLD = 2
    CIRCUIT_COOLDOWN_SECONDS = 60.0
    LOW_CONFIDENCE_COSINE = 0.40

    def __init__(
        self,
        kb_path: Path,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        vector_cache_path: Path | None = None,
        daily_call_limit: int = 200,
        rpm_limit: int = 15,
        daily_char_limit: int = 100000,
    ) -> None:
        self.kb_path = kb_path
        self.embedding_provider = embedding_provider
        self.daily_call_limit = max(1, int(daily_call_limit))
        self.rpm_limit = max(1, int(rpm_limit))
        self.daily_char_limit = max(1000, int(daily_char_limit))
        self._recent_call_ts: deque[float] = deque()
        self._quota_lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._embed_fail_count = 0
        self._embed_circuit_open_until = 0.0
        self._docs_cache: list[dict[str, Any]] | None = None
        self._docs_mtime: float = 0.0
        self._vector_cache = (
            _SqliteVectorCache(vector_cache_path or (kb_path.parent / "rag_vectors.db"))
            if embedding_provider is not None
            else None
        )
        self._ensure_kb_file()

    def _is_circuit_open(self) -> bool:
        return time.time() < self._embed_circuit_open_until

    def _record_embed_success(self) -> None:
        self._embed_fail_count = 0
        self._embed_circuit_open_until = 0.0

    def _record_embed_failure(self) -> None:
        self._embed_fail_count += 1
        if self._embed_fail_count >= self.CIRCUIT_FAILURE_THRESHOLD:
            self._embed_circuit_open_until = time.time() + self.CIRCUIT_COOLDOWN_SECONDS

    def get_embed_quota_status(self) -> dict[str, Any]:
        if self._vector_cache is None or self.embedding_provider is None:
            return {"enabled": False}
        guarded = bool(getattr(self.embedding_provider, "requires_quota_guard", True))
        if not guarded:
            return {
                "enabled": True,
                "model": self.embedding_provider.model_name,
                "quota_guarded": False,
                "unlimited": True,
                "circuit_open": self._is_circuit_open(),
                "calls_used": 0,
                "calls_limit": 0,
                "chars_used": 0,
                "chars_limit": 0,
                "rpm_limit": 0,
                "quota_exceeded": False,
            }
        usage = self._vector_cache.get_daily_usage()
        calls_used = int(usage.get("calls", 0) or 0)
        chars_used = int(usage.get("chars", 0) or 0)
        return {
            "enabled": True,
            "model": self.embedding_provider.model_name,
            "quota_guarded": True,
            "unlimited": False,
            "circuit_open": self._is_circuit_open(),
            "day": usage.get("day", ""),
            "calls_used": calls_used,
            "calls_limit": self.daily_call_limit,
            "chars_used": chars_used,
            "chars_limit": self.daily_char_limit,
            "rpm_limit": self.rpm_limit,
            "quota_exceeded": (calls_used >= self.daily_call_limit) or (chars_used >= self.daily_char_limit),
        }

    def _consume_embed_quota_or_raise(self, calls: int, chars: int) -> None:
        """在真正发送外部 HTTP 请求前执行硬额度校验（本地自托管模型免熔断，云端 API 线程安全 + 重启持久）"""
        assert self._vector_cache is not None
        if not getattr(self.embedding_provider, "requires_quota_guard", True):
            return
        with self._quota_lock:
            now = time.time()
            while self._recent_call_ts and now - self._recent_call_ts[0] > 60.0:
                self._recent_call_ts.popleft()
            if len(self._recent_call_ts) + calls > self.rpm_limit:
                raise EmbedQuotaExceededError(f"触发嵌入 API 分钟级硬上限 ({self.rpm_limit} RPM)")

            usage = self._vector_cache.get_daily_usage()
            if int(usage.get("calls", 0) or 0) + calls > self.daily_call_limit:
                raise EmbedQuotaExceededError(f"触发嵌入 API 日级调用硬上限 ({self.daily_call_limit} 次/天)")
            if int(usage.get("chars", 0) or 0) + chars > self.daily_char_limit:
                raise EmbedQuotaExceededError(f"触发嵌入 API 日级字符硬上限 ({self.daily_char_limit} 字/天)")

            for _ in range(calls):
                self._recent_call_ts.append(now)
            self._vector_cache.record_embed_call(calls=calls, chars=chars)

    @property
    def mode_name(self) -> str:
        if self.embedding_provider is not None:
            return f"hybrid_rrf({self.embedding_provider.model_name})"
        return "bm25_2gram_tag"

    def _ensure_kb_file(self) -> None:
        self.kb_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.kb_path.exists():
            self.kb_path.write_text(
                json.dumps(DEFAULT_KNOWLEDGE_DOCS, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def load_docs(self) -> list[dict[str, Any]]:
        self._ensure_kb_file()
        try:
            mtime = self.kb_path.stat().st_mtime
            if self._docs_cache is not None and mtime == self._docs_mtime:
                return self._docs_cache
            data = json.loads(self.kb_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self._docs_cache = data
                self._docs_mtime = mtime
                return data
        except Exception:
            pass
        return DEFAULT_KNOWLEDGE_DOCS

    def save_docs(self, docs: list[dict[str, Any]]) -> None:
        """原子写入知识库 JSON 文件并刷新内存缓存"""
        self.kb_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.kb_path.with_suffix(f".tmp.{int(time.time() * 1000)}")
        tmp_path.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.kb_path)
        self._docs_cache = list(docs)
        self._docs_mtime = self.kb_path.stat().st_mtime

    def upsert_doc(
        self,
        *,
        doc_id: str = "",
        title: str,
        category: str = "通用政策",
        tags: list[str] | None = None,
        content: str,
    ) -> dict[str, Any]:
        """新增或更新知识库条目（按 doc_id 幂等覆盖）"""
        clean_title = (title or "").strip()
        clean_content = (content or "").strip()
        if not clean_title or not clean_content:
            raise ValueError("知识库标题和正文均不能为空")
        clean_cat = (category or "通用政策").strip() or "通用政策"
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()][:20]

        raw_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", (doc_id or "").strip())
        if not raw_id:
            raw_id = f"policy_{_sha256(clean_title + str(time.time()))[:8]}"

        doc_obj = {
            "id": raw_id,
            "title": clean_title,
            "category": clean_cat,
            "tags": clean_tags,
            "content": clean_content,
        }
        docs = [dict(d) for d in self.load_docs()]
        replaced = False
        for i, d in enumerate(docs):
            if str(d.get("id", "")) == raw_id:
                docs[i] = doc_obj
                replaced = True
                break
        if not replaced:
            docs.append(doc_obj)
        self.save_docs(docs)
        return doc_obj

    def delete_doc(self, doc_id: str) -> bool:
        """删除指定知识库条目并清理对应向量缓存"""
        docs = [dict(d) for d in self.load_docs()]
        kept = [d for d in docs if str(d.get("id", "")) != doc_id]
        if len(kept) == len(docs):
            return False
        self.save_docs(kept)
        if self._vector_cache is not None:
            self._vector_cache.delete_doc_vector(doc_id)
        return True

    def sync_doc_vectors(self) -> dict[str, Any]:
        """增量同步文档向量（单飞行互斥锁防并发惊群）：仅对新增或正文发生变更的条目调用 Embedding"""
        if self.embedding_provider is None or self._vector_cache is None:
            return {"enabled": False, "synced": 0, "mode": self.mode_name, "quota_exceeded": False, "error": ""}
        with self._sync_lock:
            docs = self.load_docs()
            ns = self.embedding_provider.model_name
            cached = self._vector_cache.get_doc_vectors(ns)
            missing_docs: list[tuple[str, str, dict[str, str]]] = []
            for doc in docs:
                did = str(doc.get("id", ""))
                title = str(doc.get("title", ""))
                body = f"{' '.join(doc.get('tags', []))} {doc.get('content', '')}".strip()
                h = _sha256(f"{title}\n{body}")
                if did not in cached or cached[did][0] != h:
                    missing_docs.append((did, h, {"title": title, "text": body}))
            if not missing_docs:
                return {"enabled": True, "synced": 0, "mode": self.mode_name, "quota_exceeded": False, "error": ""}
            try:
                total_chars = sum(len(x[2].get("title", "")) + len(x[2].get("text", "")) for x in missing_docs)
                batch_calls = max(1, (len(missing_docs) + 99) // 100)
                self._consume_embed_quota_or_raise(calls=batch_calls, chars=total_chars)
                vectors = self.embedding_provider.embed_documents([x[2] for x in missing_docs])
                self._record_embed_success()
                synced = 0
                for (did, h, _), vec in zip(missing_docs, vectors):
                    if vec:
                        self._vector_cache.put_doc_vector(did, ns, h, vec)
                        synced += 1
                return {"enabled": True, "synced": synced, "mode": self.mode_name, "quota_exceeded": False, "error": ""}
            except EmbedQuotaExceededError as exc:
                return {"enabled": True, "synced": 0, "mode": "bm25_quota_guard", "quota_exceeded": True, "error": str(exc)}
            except Exception as exc:
                self._record_embed_failure()
                return {"enabled": True, "synced": 0, "mode": "bm25", "quota_exceeded": False, "error": str(exc)[:180]}

    async def aupsert_and_sync(
        self,
        *,
        doc_id: str = "",
        title: str,
        category: str = "通用政策",
        tags: list[str] | None = None,
        content: str,
    ) -> dict[str, Any]:
        doc = await asyncio.to_thread(
            self.upsert_doc,
            doc_id=doc_id,
            title=title,
            category=category,
            tags=tags,
            content=content,
        )
        sync_info = await asyncio.to_thread(self.sync_doc_vectors)
        return {"doc": doc, "sync": sync_info}

    async def adelete_doc(self, doc_id: str) -> bool:
        return await asyncio.to_thread(self.delete_doc, doc_id)

    async def asearch(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """异步检索入口：将同步 HTTP Embedding / SQLite I/O 卸载至线程池，绝不阻塞 FastAPI 事件循环"""
        return await asyncio.to_thread(self.search, query, top_k)

    def _bm25_rank(self, query: str, docs: list[dict[str, Any]]) -> list[tuple[float, dict[str, Any]]]:
        q_tokens = _tokenize_zh(query)
        if not q_tokens:
            return []

        q_set = set(q_tokens)
        n_docs = max(len(docs), 1)
        doc_token_lists: list[list[str]] = []
        df: dict[str, int] = {}

        for doc in docs:
            combined = f"{doc.get('title', '')} {' '.join(doc.get('tags', []))} {doc.get('content', '')}"
            toks = _tokenize_zh(combined)
            doc_token_lists.append(toks)
            for t in set(toks):
                df[t] = df.get(t, 0) + 1

        avg_len = sum(len(t) for t in doc_token_lists) / n_docs if doc_token_lists else 1.0
        scored: list[tuple[float, dict[str, Any]]] = []

        for doc, toks in zip(docs, doc_token_lists):
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1

            score = 0.0
            dl = max(len(toks), 1)
            k1, b = 1.5, 0.75
            for qt in q_set:
                if qt not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                freq = tf[qt]
                # 降低中文单字偶发碰撞权重（0.25），强化 2-gram 词组（2.0），防止词面噪声反超语义向量
                weight = 2.0 if len(qt) >= 2 else 0.25
                score += weight * idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / avg_len))

            for tag in doc.get("tags", []):
                if tag and tag.lower() in query.lower():
                    score += 3.5

            if score > 0:
                scored.append((round(score, 4), doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def _dense_rank(self, query: str, docs: list[dict[str, Any]]) -> list[tuple[float, dict[str, Any]]]:
        assert self.embedding_provider is not None and self._vector_cache is not None
        if self._is_circuit_open():
            return []
        if not _tokenize_zh(query):
            return []

        ns = self.embedding_provider.model_name
        cached = self._vector_cache.get_doc_vectors(ns)

        # 1. 增量检查文档向量：小批缺失在短超时内单飞行同步；大批缺失后台异步补齐，绝不阻塞实时对话
        missing_docs: list[tuple[str, str, dict[str, str]]] = []
        doc_vec_map: dict[str, list[float]] = {}
        for doc in docs:
            doc_id = str(doc.get("id", ""))
            title = str(doc.get("title", ""))
            body = f"{' '.join(doc.get('tags', []))} {doc.get('content', '')}".strip()
            h = _sha256(f"{title}\n{body}")
            if doc_id in cached and cached[doc_id][0] == h:
                doc_vec_map[doc_id] = cached[doc_id][1]
            else:
                missing_docs.append((doc_id, h, {"title": title, "text": body}))

        if missing_docs:
            if len(missing_docs) > 10:
                threading.Thread(target=self.sync_doc_vectors, daemon=True).start()
                if not doc_vec_map:
                    return []
            else:
                with self._sync_lock:
                    cached_again = self._vector_cache.get_doc_vectors(ns)
                    still_missing = []
                    for doc_id, h, payload in missing_docs:
                        if doc_id in cached_again and cached_again[doc_id][0] == h:
                            doc_vec_map[doc_id] = cached_again[doc_id][1]
                        else:
                            still_missing.append((doc_id, h, payload))
                    if still_missing:
                        total_chars = sum(
                            len(item[2].get("title", "")) + len(item[2].get("text", "")) for item in still_missing
                        )
                        batch_calls = max(1, (len(still_missing) + 99) // 100)
                        self._consume_embed_quota_or_raise(calls=batch_calls, chars=total_chars)
                        if isinstance(self.embedding_provider, OpenAICompatibleEmbeddingProvider):
                            live_doc_timeout = min(max(self.embedding_provider.timeout_s * 1.5, 4.0), 5.5)
                            vectors = self.embedding_provider.embed_documents(
                                [item[2] for item in still_missing],
                                timeout_override=live_doc_timeout,
                            )
                        else:
                            vectors = self.embedding_provider.embed_documents([item[2] for item in still_missing])
                        for (doc_id, h, _), vec in zip(still_missing, vectors):
                            if vec:
                                self._vector_cache.put_doc_vector(doc_id, ns, h, vec)
                                doc_vec_map[doc_id] = vec

        # 2. 归一化 Query 并命中本地缓存（高频问题 ~10ms，0 穿透）
        norm_q = re.sub(r"[\s，。！？!?,~～]+", "", query.strip().lower())
        q_hash = _sha256(norm_q or query.strip())
        q_vec = self._vector_cache.get_query_vector(q_hash, ns)
        if q_vec is None:
            self._consume_embed_quota_or_raise(calls=1, chars=len(query.strip()))
            q_vec = self.embedding_provider.embed_query(query.strip())
            if q_vec:
                self._vector_cache.put_query_vector(q_hash, ns, q_vec)

        self._record_embed_success()
        if not q_vec:
            return []

        scored: list[tuple[float, dict[str, Any]]] = []
        for doc in docs:
            vec = doc_vec_map.get(str(doc.get("id", "")))
            if not vec:
                continue
            sim = _dot(q_vec, vec)
            scored.append((round(sim, 4), doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        docs = self.load_docs()
        bm25_ranked = self._bm25_rank(query, docs)

        if self.embedding_provider is not None and query.strip() and _tokenize_zh(query):
            try:
                dense_ranked = self._dense_rank(query, docs)
                if dense_ranked:
                    bm25_score_map = {str(d.get("id", "")): float(s) for s, d in bm25_ranked}
                    dense_sim_map = {str(d.get("id", "")): float(sim) for sim, d in dense_ranked}
                    doc_by_id = {str(d.get("id", "")): d for d in docs}

                    # 平滑分数融合：消除传统 RRF 在「零词面重叠」时的排名断层，兼顾强语义理解与关键词/标签精确加权
                    hybrid_scores: dict[str, float] = {}
                    for did in doc_by_id:
                        d_sim = max(0.0, dense_sim_map.get(did, 0.0))
                        b_raw = max(0.0, bm25_score_map.get(did, 0.0))
                        b_norm = b_raw / (b_raw + self.BM25_NORM_K) if b_raw > 0 else 0.0
                        hybrid_scores[did] = self.W_DENSE * d_sim + self.W_BM25 * b_norm

                    max_cos = dense_ranked[0][0] if dense_ranked else 0.0
                    low_conf = max_cos < self.LOW_CONFIDENCE_COSINE
                    fused = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
                    return [
                        {
                            "id": did,
                            "title": doc_by_id[did].get("title", ""),
                            "category": doc_by_id[did].get("category", ""),
                            "content": doc_by_id[did].get("content", ""),
                            "score": round(score, 5),
                            "dense_sim": dense_sim_map.get(did, 0.0),
                            "low_confidence": low_conf,
                            "retrieval": "hybrid_rrf",
                        }
                        for did, score in fused[:top_k]
                        if did in doc_by_id
                    ]
            except EmbedQuotaExceededError:
                return [
                    {
                        "id": d.get("id", ""),
                        "title": d.get("title", ""),
                        "category": d.get("category", ""),
                        "content": d.get("content", ""),
                        "score": s,
                        "retrieval": "bm25_quota_guard",
                    }
                    for s, d in bm25_ranked[:top_k]
                ]
            except Exception:
                # 嵌入服务异常或超时时立即计入熔断并无感降级纯 BM25，保障客服永不中断
                self._record_embed_failure()

        return [
            {
                "id": d.get("id", ""),
                "title": d.get("title", ""),
                "category": d.get("category", ""),
                "content": d.get("content", ""),
                "score": s,
                "retrieval": "bm25",
            }
            for s, d in bm25_ranked[:top_k]
        ]
