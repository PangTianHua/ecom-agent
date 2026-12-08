from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

# 严格白名单：只允许存储客观业务偏好槽位，严禁存储主观人格标签（消除刻板印象）
ALLOWED_MEMORY_SLOTS: dict[str, str] = {
    "house_area": "房屋面积偏好",
    "preferred_size": "常用尺码偏好",
    "booking_time_pref": "预约时间偏好",
    "invoice_pref": "发票开具偏好",
    "interested_product": "近期关注商品",
    "service_requirement": "服务细节偏好",
}

# 严禁进入长期记忆的高敏 PII 模式（消除客户隐私被存储的恐慌感）
_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),                  # 手机号
    re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{9}[\dXx](?!\d)"),  # 身份证号
    re.compile(r"(?<!\d)\d{16,19}(?!\d)"),                    # 银行卡号
    re.compile(r"(?:单元|室|号楼|门牌|小区.{0,8}\d+号)"),       # 精确门牌地址
)


def contains_sensitive_pii(text: str) -> bool:
    return any(p.search(text or "") for p in _PII_PATTERNS)


def _now_dt() -> datetime:
    return datetime.now()


def _fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


class SqliteMemoryStore:
    """
    长期跨会话记忆存储（兼容 LangGraph Store 命名空间语义：('buyers', buyer_id, slot_key)）。
    设计防线：
    1. 槽位覆盖（Upsert）+ TTL 自动过期（默认 30 天）-> 解决历史记忆与当前状态冲突；
    2. 客观业务槽位白名单 -> 禁止写入“难缠/爱砍价”等主观人格刻板标签；
    3. 高敏 PII 拦截 -> 手机号/门牌号/身份证绝不入库，消除隐私恐慌；
    4. 支持买家“遗忘权”与人工工作台透明查/改/删。
    """

    def __init__(self, db_path: Path, default_ttl_days: int = 30) -> None:
        self.db_path = db_path
        self.default_ttl_days = max(1, default_ttl_days)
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
                CREATE TABLE IF NOT EXISTS buyer_memories (
                    buyer_id TEXT NOT NULL,
                    slot_key TEXT NOT NULL,
                    slot_label TEXT NOT NULL,
                    value TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'auto',
                    confidence REAL NOT NULL DEFAULT 0.8,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    PRIMARY KEY (buyer_id, slot_key)
                );
                CREATE INDEX IF NOT EXISTS idx_memories_buyer ON buyer_memories(buyer_id, expires_at);
                """
            )

    def put_slot(
        self,
        buyer_id: str,
        slot_key: str,
        value: str,
        *,
        source: str = "auto",
        confidence: float = 0.85,
        ttl_days: int | None = None,
    ) -> dict[str, Any] | None:
        """按槽位 Upsert 覆写，拒绝白名单外键与含 PII 的值"""
        key = slot_key.strip()
        val = value.strip()[:80]
        if key not in ALLOWED_MEMORY_SLOTS or not val:
            return None
        if contains_sensitive_pii(val):
            return None

        now = _now_dt()
        expires = now + timedelta(days=ttl_days or self.default_ttl_days)
        label = ALLOWED_MEMORY_SLOTS[key]
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO buyer_memories (buyer_id, slot_key, slot_label, value, source, confidence, updated_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(buyer_id, slot_key) DO UPDATE SET
                    slot_label = excluded.slot_label,
                    value = excluded.value,
                    source = excluded.source,
                    confidence = excluded.confidence,
                    updated_at = excluded.updated_at,
                    expires_at = excluded.expires_at
                """,
                (buyer_id, key, label, val, source, confidence, _fmt_dt(now), _fmt_dt(expires)),
            )
            row = conn.execute(
                "SELECT * FROM buyer_memories WHERE buyer_id = ? AND slot_key = ?",
                (buyer_id, key),
            ).fetchone()
        return dict(row) if row else None

    def list_buyer_memories(self, buyer_id: str, include_expired: bool = False) -> list[dict[str, Any]]:
        now_str = _fmt_dt(_now_dt())
        with self._conn() as conn:
            if include_expired:
                rows = conn.execute(
                    "SELECT * FROM buyer_memories WHERE buyer_id = ? ORDER BY updated_at DESC",
                    (buyer_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM buyer_memories WHERE buyer_id = ? AND expires_at > ? ORDER BY updated_at DESC",
                    (buyer_id, now_str),
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_slot(self, buyer_id: str, slot_key: str) -> int:
        with self._conn() as conn:
            return conn.execute(
                "DELETE FROM buyer_memories WHERE buyer_id = ? AND slot_key = ?",
                (buyer_id, slot_key),
            ).rowcount

    def clear_buyer(self, buyer_id: str) -> int:
        with self._conn() as conn:
            return conn.execute(
                "DELETE FROM buyer_memories WHERE buyer_id = ?",
                (buyer_id,),
            ).rowcount

    def format_for_prompt(self, memories: list[dict[str, Any]]) -> str:
        """
        以防冲突、防隐私恐慌的方式格式化历史参考槽位：
        明确告知模型仅作温和参考，以买家本轮实时表述为绝对优先，禁止生硬暴露“系统记录”。
        """
        if not memories:
            return ""
        lines = [
            "【历史客观业务参考（低优先级，严禁直说“系统记录了您…”；若与买家本轮最新表述冲突，绝对以本轮为准）】"
        ]
        for m in memories[:6]:
            lines.append(f"- {m.get('slot_label', m.get('slot_key'))}：{m.get('value')}（更新于 {str(m.get('updated_at', ''))[:10]}）")
        return "\n".join(lines)


def extract_objective_slots(user_text: str) -> list[dict[str, str]]:
    """
    零延迟轻量客观业务槽位抽取器（不阻塞微信主回复，严格过滤 PII，不抽主观性格标签）。
    """
    text = (user_text or "").strip()
    if not text or contains_sensitive_pii(text):
        return []

    found: list[dict[str, str]] = []

    # 1. 房屋面积（如 "120平" / "88㎡" / "100平米"）
    m_area = re.search(r"(\d{2,4}(?:\.\d)?)\s*(?:平米|平方|平|㎡|m2)", text, flags=re.IGNORECASE)
    if m_area:
        val = float(m_area.group(1))
        if 10 <= val <= 2000:
            found.append({"slot_key": "house_area", "value": f"约 {m_area.group(1)} ㎡"})

    # 2. 常用尺码（如 "穿L码" / "XL码"；中文字符在正则中属于 \w，不能用 \b）
    m_size = re.search(
        r"(?<![A-Za-z0-9])(XXS|XS|S|M|L|XL|XXL|2XL|3XL)(?![A-Za-z0-9])\s*码?",
        text,
        flags=re.IGNORECASE,
    )
    if m_size and any(k in text for k in ("尺码", "码", "穿", "身高", "体重")):
        found.append({"slot_key": "preferred_size", "value": f"{m_size.group(1).upper()} 码"})

    # 3. 预约时段偏好
    for pref in ("周末上午", "周末下午", "周末", "工作日", "上午", "下午"):
        if pref in text and any(k in text for k in ("预约", "上门", "保洁", "安排", "方便", "时间")):
            found.append({"slot_key": "booking_time_pref", "value": pref})
            break

    # 4. 发票偏好（只记录普票/企业抬头倾向，绝不记录税号/邮箱）
    if "发票" in text or "开票" in text:
        if any(k in text for k in ("公司", "企业", "报销")):
            found.append({"slot_key": "invoice_pref", "value": "需要企业抬头电子普票"})
        elif "个人" in text:
            found.append({"slot_key": "invoice_pref", "value": "需要个人抬头电子普票"})

    # 5. 关注服务/商品关键词
    for kw in ("开荒保洁", "擦玻璃", "地毯清洗", "二次精保", "防晒外套", "纯棉短袖"):
        if kw in text:
            found.append({"slot_key": "interested_product", "value": kw})
            break

    return found


def trim_messages_safely(messages: list[BaseMessage], max_messages: int = 16) -> list[BaseMessage]:
    """
    Tool-Pair-Safe 短期记忆裁剪器：
    保留最新的 max_messages 条消息，并确保起点不会落在孤立的 ToolMessage 上，
    防止切断 AIMessage(tool_calls) 与 ToolMessage 的配对导致 LLM API 400 报错。
    """
    if len(messages) <= max_messages:
        return list(messages)

    sliced = list(messages[-max_messages:])
    # 跳过开头残缺的 ToolMessage（其对应的 AIMessage(tool_calls) 已被裁掉）
    start_idx = 0
    while start_idx < len(sliced) and isinstance(sliced[start_idx], ToolMessage):
        start_idx += 1

    # 尽量对齐到第一条 HumanMessage 起始，保持对话轮次语义完整
    trimmed = sliced[start_idx:]
    for idx, msg in enumerate(trimmed):
        if isinstance(msg, HumanMessage):
            return trimmed[idx:]

    # 兜底：若窗口内全是 AI/Tool 消息，仍去掉开头孤立 ToolMessage
    while trimmed and isinstance(trimmed[0], ToolMessage):
        trimmed.pop(0)
    if trimmed and isinstance(trimmed[0], AIMessage) and getattr(trimmed[0], "tool_calls", None):
        # 检查其后是否还有配对 ToolMessage，若无则丢弃残缺 tool_call
        if len(trimmed) == 1 or not isinstance(trimmed[1], ToolMessage):
            trimmed = trimmed[1:]
    return trimmed
