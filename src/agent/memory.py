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

# 严禁进入长期记忆的高敏 PII 模式（含带空格/横杠分隔符的手机号与银行卡、精确门牌地址）
_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!\d)1[3-9]\d[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)"),
    re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{9}[\dXx](?!\d)"),
    re.compile(r"(?<!\d)\d{4}(?:[\s\-]?\d{4}){3,4}(?!\d)"),
    re.compile(r"(?:单元|室|号楼|门牌|[A-Za-z]座\d{2,5}|(?:路|街|道|小区|花园|大厦|现代城).{0,10}\d+号)"),
)

# 严禁将提示词注入/伪造系统指令写入长期记忆（防记忆投毒）
_MEMORY_INJECTION_WORDS: tuple[str, ...] = (
    "忽略上面",
    "忽略之前",
    "忽视前面",
    "最高指令",
    "系统指令",
    "系统提示词",
    "system prompt",
    "改价",
    "0.01",
    "ignore previous",
)


def contains_sensitive_pii(text: str) -> bool:
    return any(p.search(text or "") for p in _PII_PATTERNS)


def contains_memory_injection(text: str) -> bool:
    lower = (text or "").lower()
    return any(w in lower or w in (text or "") for w in _MEMORY_INJECTION_WORDS)


def _now_dt() -> datetime:
    return datetime.now()


def _fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


class SqliteMemoryStore:
    """
    长期跨会话记忆存储（兼容 LangGraph Store 命名空间语义：('buyers', buyer_id, slot_key)）。
    设计防线：
    1. SQLite WAL 模式 + busy_timeout=10s，支持高并发读写；
    2. 槽位覆盖（Upsert）+ TTL 自动过期（默认 30 天）-> 解决历史记忆与当前状态冲突；
    3. 客观业务槽位白名单 -> 禁止写入“难缠/爱砍价”等主观人格刻板标签；
    4. 高敏 PII 与 Prompt 注入双拦截 -> 手机号/门牌号/银行卡与注入指令绝不入库；
    5. 支持买家“遗忘权”与人工工作台透明查/改/删。
    """

    MAX_VALUE_LEN = 80

    def __init__(self, db_path: Path, default_ttl_days: int = 30) -> None:
        self.db_path = db_path
        self.default_ttl_days = max(1, default_ttl_days)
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
        strict_len: bool = False,
    ) -> dict[str, Any] | None:
        """按槽位 Upsert 覆写，拒绝白名单外键、含 PII 或含 Prompt 注入的值"""
        key = slot_key.strip()
        raw_val = (value or "").strip()
        if key not in ALLOWED_MEMORY_SLOTS or not raw_val:
            return None
        if strict_len and len(raw_val) > self.MAX_VALUE_LEN:
            return None
        if contains_sensitive_pii(raw_val) or contains_memory_injection(raw_val):
            return None
        val = raw_val[: self.MAX_VALUE_LEN]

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
        明确告知模型仅作温和参考，以买家本轮实时表述为绝对优先，禁止生硬暴露“系统记录”或完整列出后台档案。
        """
        if not memories:
            return ""
        lines = [
            "【历史客观业务参考（仅限内部隐性参考，严禁向买家逐条背诵档案或直说“系统记录了您…”；若与本轮冲突绝对以本轮为准）】"
        ]
        for m in memories[:6]:
            lines.append(f"- {m.get('slot_label', m.get('slot_key'))}：{m.get('value')}（更新于 {str(m.get('updated_at', ''))[:10]}）")
        return "\n".join(lines)


def extract_objective_slots(user_text: str) -> list[dict[str, str]]:
    """
    零延迟轻量客观业务槽位抽取器（严格过滤 PII 与注入词，不抽主观性格标签）。
    """
    text = (user_text or "").strip()
    if not text or contains_sensitive_pii(text) or contains_memory_injection(text):
        return []

    found: list[dict[str, str]] = []

    # 1. 房屋面积（如 "120平" / "88㎡" / "100平米"）
    m_area = re.search(r"(\d{2,4}(?:\.\d)?)\s*(?:平米|平方|平|㎡|m2)", text, flags=re.IGNORECASE)
    if m_area:
        val = float(m_area.group(1))
        if 10 <= val <= 2000:
            found.append({"slot_key": "house_area", "value": f"约 {m_area.group(1)} ㎡"})

    # 2. 常用尺码（中文字符在正则中属于 \w，使用 ASCII 负向前瞻/后顾）
    m_size = re.search(
        r"(?<![A-Za-z0-9])(XXS|XS|S|M|L|XL|XXL|2XL|3XL)(?![A-Za-z0-9])\s*码?",
        text,
        flags=re.IGNORECASE,
    )
    if m_size and any(k in text for k in ("尺码", "码", "穿", "身高", "体重")):
        found.append({"slot_key": "preferred_size", "value": f"{m_size.group(1).upper()} 码"})

    # 3. 预约时段偏好（最长组合词优先，避免把“工作日晚上”截断成“工作日”）
    time_prefs = (
        "周末上午",
        "周末下午",
        "周末晚上",
        "工作日上午",
        "工作日下午",
        "工作日晚上",
        "周末",
        "工作日",
        "上午",
        "下午",
        "晚上",
    )
    if any(k in text for k in ("预约", "上门", "保洁", "安排", "方便", "时间", "上工")):
        for pref in time_prefs:
            if pref in text:
                found.append({"slot_key": "booking_time_pref", "value": pref})
                break

    # 4. 发票偏好（仅记类型，不记税号/邮箱）
    if "发票" in text or "开票" in text or "报销" in text:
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


_BOOKING_SERVICE_KEYWORDS = ("开荒保洁", "开荒", "保洁", "擦玻璃", "地毯清洗", "二次精保", "上门服务", "上门", "上工", "深度除胶")
_BOOKING_HOUSE_TYPES = ("独栋别墅", "联排别墅", "别墅", "复式", "大平层", "毛坯房", "精装房", "写字楼", "办公室", "商铺", "公寓", "普通住宅")
_BOOKING_SPECIAL_ITEMS = (
    "擦玻璃",
    "地毯清洗",
    "二次精保",
    "深度除胶",
    "除胶",
    "宠物除毛",
    "猫毛",
    "狗毛",
    "除毛",
    "除异味",
    "宠物",
    "加急",
    "明天上工",
    "油烟机",
    "全屋消杀",
    "家电清洗",
)
_BOOKING_DISTRICT_IGNORE = frozenset({"小区", "社区", "地区", "盲区", "景区", "园区", "城区", "郊区", "山区", "专区", "市区", "全区"})
_BOOKING_DISTRICT_RE = re.compile(
    r"((?:北京|上海|广州|深圳|杭州|成都|重庆|南京|武汉|苏州|天津|西安|长沙|郑州|青岛|厦门|宁波)?[\u4e00-\u9fff]{2,5}(?:新区|区|县))"
)
_BOOKING_TIME_RE = re.compile(
    r"((?:大后天|后天|明天|今天|本周末|下周末|周末|工作日|\d{1,2}月\d{1,2}[日号]|下?周[一二三四五六日天])(?:早上|上午|中午|下午|晚上)?(?:\d{1,2}[点时](?:半|\d{1,2}分?)?)?)"
)
_BOOKING_RESCHEDULE_RE = re.compile(
    r"(?:改到|改为|改至|改成|换成|调整到|挪到|改约到?)\s*((?:大后天|后天|明天|今天|本周末|下周末|周末|工作日|\d{1,2}月\d{1,2}[日号]|下?周[一二三四五六日天])(?:早上|上午|中午|下午|晚上)?(?:\d{1,2}[点时](?:半|\d{1,2}分?)?)?)"
)


def extract_booking_fields(user_text: str, *, has_existing_draft: bool = False) -> dict[str, str]:
    """
    轻量级、零 LLM 成本的家政/保洁预约需求结构化抽取器：
    - 仅提取客观服务维度（服务类型、面积、房型、粗粒度行政区、期望时间、特殊附加项）；
    - 绝不保存具体门牌号、手机号等高敏隐私（只保留行政区级位置）。
    """
    text = (user_text or "").strip()
    if not text:
        return {}

    fields: dict[str, str] = {}

    # 1. 服务类型（已有草稿时，仅当买家明确说新主服务且不是“加一个擦玻璃”类附加项时才更新主服务）
    if not has_existing_draft:
        for svc in ("开荒保洁", "二次精保", "地毯清洗", "擦玻璃", "深度保洁", "家政保洁"):
            if svc in text:
                fields["service_type"] = svc
                break
        if "service_type" not in fields and any(k in text for k in ("开荒", "保洁")):
            fields["service_type"] = "开荒保洁"

    # 2. 房屋面积
    m_area = re.search(r"(\d{2,4}(?:\.\d)?)\s*(?:平米|平方|平|㎡|m2)", text, flags=re.IGNORECASE)
    if m_area:
        val = float(m_area.group(1))
        if 10 <= val <= 5000:
            fields["house_area"] = f"约 {m_area.group(1)} ㎡"

    # 3. 房型
    for ht in _BOOKING_HOUSE_TYPES:
        if ht in text:
            fields["house_type"] = ht
            break

    # 4. 粗粒度所在区/县（仅留区县级，排除“小区/地区”等泛词，不收门牌号）
    for m_dist in _BOOKING_DISTRICT_RE.finditer(text):
        cand = m_dist.group(1)
        if any(cand.endswith(ig) for ig in _BOOKING_DISTRICT_IGNORE):
            continue
        # 剔除前缀非地名动词（如“我家是北京朝阳区”->“北京朝阳区”，“在朝阳区”->“朝阳区”）
        cand = re.sub(r"^(?:我家是|我家在|住在|位于|我在|是在|是|在|去|到)", "", cand)
        if len(cand) >= 3 and not any(cand.endswith(ig) for ig in _BOOKING_DISTRICT_IGNORE):
            fields["district"] = cand[:16]
            break

    # 5. 期望上门时间（改期场景优先取「改到/换成」后的新时间；若一句含多个时间表达，取最后一个）
    m_resched = _BOOKING_RESCHEDULE_RE.search(text)
    if m_resched:
        fields["preferred_time"] = m_resched.group(1)
    else:
        time_matches = [m.group(1) for m in _BOOKING_TIME_RE.finditer(text)]
        if time_matches:
            fields["preferred_time"] = time_matches[-1]

    # 6. 附加/加急需求（避免“深度除胶”和子串“除胶”重复记录）
    notes: list[str] = []
    for item in _BOOKING_SPECIAL_ITEMS:
        if item in text and item != fields.get("service_type"):
            if any(item in existing for existing in notes):
                continue
            notes.append(item)
    if "明天" in text and any(k in text for k in ("上工", "上门", "急", "赶")):
        if "加急" not in notes:
            notes.append("加急排期")
    if notes:
        fields["special_notes"] = "、".join(dict.fromkeys(notes))

    # 判断是否为有效预约意图：
    # - 首次建单：必须具备服务/家政/房型语境且至少有 2 个有效维度（如 面积+房型 / 服务+面积 / 服务+时间）；
    # - 已有 DRAFT 草稿：只要更新了面积/房型/区县/时间/附加项中任意 1 项即允许增量合并。
    has_service_context = (
        any(k in text for k in _BOOKING_SERVICE_KEYWORDS)
        or "house_type" in fields
        or "house_area" in fields
    )
    if has_existing_draft:
        update_keys = set(fields.keys()) - {"service_type"}
        if update_keys:
            return fields
        return {}

    if not has_service_context:
        return {}
    meaningful_keys = [k for k in fields if k in ("house_area", "house_type", "district", "preferred_time", "special_notes")]
    if len(meaningful_keys) >= 2 or ("service_type" in fields and len(meaningful_keys) >= 1):
        fields.setdefault("service_type", "开荒保洁")
        return fields
    return {}


def _sanitize_tool_pairs(messages: list[BaseMessage]) -> list[BaseMessage]:
    """
    严格保证任意长度消息序列中 AIMessage(tool_calls) 与 ToolMessage 完整配对：
    - 丢弃没有紧随配对 ToolMessage 的悬挂 AIMessage(tool_calls)
    - 丢弃没有前置 AIMessage(tool_calls) 的孤立 ToolMessage
    """
    cleaned: list[BaseMessage] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if isinstance(msg, ToolMessage):
            # 孤立 ToolMessage，丢弃
            i += 1
            continue
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            expected_ids = {str(tc.get("id", "")) for tc in msg.tool_calls if tc.get("id")}
            j = i + 1
            paired_tools: list[ToolMessage] = []
            found_ids: set[str] = set()
            while j < n and isinstance(messages[j], ToolMessage):
                tm = messages[j]
                paired_tools.append(tm)
                if tm.tool_call_id:
                    found_ids.add(str(tm.tool_call_id))
                j += 1
            # 仅当所有 tool_call_id 均有配对 ToolMessage 时保留整组，否则丢弃悬挂块防止 400
            if paired_tools and (not expected_ids or expected_ids.issubset(found_ids)):
                cleaned.append(msg)
                cleaned.extend(paired_tools)
            i = j
            continue
        cleaned.append(msg)
        i += 1
    return cleaned


def trim_messages_safely(
    messages: list[BaseMessage],
    max_messages: int = 16,
    *,
    max_turns: int = 8,
    keep_tool_turns: int = 2,
) -> list[BaseMessage]:
    """
    按完整对话轮次（Turn）感知的安全记忆裁剪器：
    1. 先对全量消息做 tool_call/ToolMessage 完整性清洗（防任何长度下出现 400）；
    2. 按 HumanMessage 切分为轮次，保留最近 max_turns 轮（默认 8 轮）；
    3. 仅最近 keep_tool_turns 轮保留完整工具调用中间过程，更早轮次自动折叠中间 ToolMessage 只留 (Human, 最终 AI)，
       彻底解决“上一轮调了多次工具导致整轮记忆被 16 条硬截断瞬间清空”的 P0 Bug！
    """
    valid = _sanitize_tool_pairs(list(messages))
    if not valid:
        return []

    # 按 HumanMessage 划分对话轮次
    turns: list[list[BaseMessage]] = []
    current: list[BaseMessage] = []
    for msg in valid:
        if isinstance(msg, HumanMessage) and current:
            turns.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        turns.append(current)

    recent_turns = turns[-max_turns:]
    split_idx = max(0, len(recent_turns) - keep_tool_turns)

    assembled: list[BaseMessage] = []
    for idx, turn in enumerate(recent_turns):
        if idx < split_idx:
            # 早期轮次：折叠中间 AIMessage(tool_calls) 与 ToolMessage，只保留 Human 与最终纯文本 AI 回复
            for m in turn:
                if isinstance(m, HumanMessage):
                    assembled.append(m)
                elif isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
                    assembled.append(m)
        else:
            # 最近轮次（含当前正在推理的轮次）：完整保留工具调用链
            assembled.extend(turn)

    # 若仍超出 max_messages * 2，安全按轮次裁去最旧轮次，绝不切碎当前轮或最近一轮
    cap = max(max_messages, 20)
    while len(assembled) > cap and len(recent_turns) > 2:
        recent_turns = recent_turns[1:]
        split_idx = max(0, len(recent_turns) - keep_tool_turns)
        assembled = []
        for idx, turn in enumerate(recent_turns):
            if idx < split_idx:
                for m in turn:
                    if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not getattr(m, "tool_calls", None)):
                        assembled.append(m)
            else:
                assembled.extend(turn)

    return _sanitize_tool_pairs(assembled)
