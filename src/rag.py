import json
import math
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class EmbeddingProvider(ABC):
    """
    预留在线/本地向量嵌入模型扩展接口（如后续接入 Google Gemini gemini-embedding-2）。
    接入后可与现有 BM25 词法召回做 RRF 混合检索（Hybrid RAG），网络异常自动降级纯 BM25。
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """返回嵌入模型标识（用于向量缓存命名空间隔离）"""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量编码知识库文档"""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """编码单条用户查询"""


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
        "tags": ["保洁", "开荒", "擦玻璃", "地毯清洗", "预约", "上门", "服务范围"],
        "content": (
            "开荒保洁、擦玻璃、地毯清洗、二次精保等家政服务下单后，请提前至少 24 小时联系客服确认上门日期、地址及房屋面积。"
            "服务人员自带基础清洁工具与环保除垢清洁剂，如需增加面积或深度除胶等附加项目，以上门前确认报价为准。"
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


class LocalKnowledgeRAG:
    """
    轻量零依赖本地电商知识库检索引擎（BM25-like + Tag 加权）。
    首次启动自动在 data/knowledge_base.json 落盘，支持商家随时编辑扩展，无需向量数据库即可秒级检索。
    """

    def __init__(self, kb_path: Path) -> None:
        self.kb_path = kb_path
        self._ensure_kb_file()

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
            data = json.loads(self.kb_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
        return DEFAULT_KNOWLEDGE_DOCS

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        docs = self.load_docs()
        q_tokens = _tokenize_zh(query)
        if not q_tokens:
            return docs[:top_k]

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
                # 2-gram 词匹配权重更高
                weight = 1.8 if len(qt) >= 2 else 0.7
                score += weight * idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / avg_len))

            # Tag 直接命中加权
            for tag in doc.get("tags", []):
                if tag and tag.lower() in query.lower():
                    score += 3.5

            if score > 0:
                scored.append((round(score, 3), doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "id": d.get("id", ""),
                "title": d.get("title", ""),
                "category": d.get("category", ""),
                "content": d.get("content", ""),
                "score": s,
            }
            for s, d in scored[:top_k]
        ]
