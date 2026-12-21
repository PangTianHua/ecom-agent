from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from src.agent.llm import extract_text_content, invoke_llm_with_retry, strip_thinking_only
from src.agent.staff_memory import StaffRagMemoryStore


def estimate_text_tokens(text: str) -> int:
    """混合中英文 Token 估算（中文 ~1.5 字符/token，ASCII/JSON ~3.8 字符/token）。"""
    if not text:
        return 0
    zh_chars = len(re.findall(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]", text))
    other_chars = max(0, len(text) - zh_chars)
    return int(zh_chars / 1.5 + other_chars / 3.8) + 1


def estimate_messages_tokens(
    messages: list[BaseMessage],
    *,
    system_prompt: str = "",
    tool_schemas: list[dict[str, Any]] | None = None,
) -> int:
    total = estimate_text_tokens(system_prompt)
    if tool_schemas:
        total += estimate_text_tokens(json.dumps(tool_schemas, ensure_ascii=False))
    for msg in messages or []:
        total += 6  # role / framing overhead
        total += estimate_text_tokens(extract_text_content(getattr(msg, "content", "")))
        tcs = getattr(msg, "tool_calls", None) or []
        if tcs:
            total += estimate_text_tokens(json.dumps(tcs, ensure_ascii=False))
    return total


def split_messages_for_compaction(
    messages: list[BaseMessage],
    keep_recent_turns: int = 6,
) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """
    将对话切分为 (older_to_compact, recent_to_keep)：
    - 从尾部向前数 keep_recent_turns 个 HumanMessage 边界；
    - 绝不让 recent 从孤立 ToolMessage 开始，绝不拆散 AIMessage(tool_calls)+ToolMessage 配对。
    """
    msgs = list(messages or [])
    if not msgs:
        return [], []
    target_turns = max(1, int(keep_recent_turns or 6))
    human_indices = [i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)]
    if len(human_indices) <= target_turns:
        # 轮次不多但消息很长时，至少保留最后 2 条且不切断工具对
        cut = max(0, len(msgs) - 2)
    else:
        cut = human_indices[-target_turns]

    while cut > 0 and isinstance(msgs[cut], ToolMessage):
        cut -= 1
    while cut > 0 and isinstance(msgs[cut - 1], AIMessage) and (msgs[cut - 1].tool_calls or []):
        cut -= 1
    return msgs[:cut], msgs[cut:]


def _format_messages_for_summary(messages: list[BaseMessage], max_chars: int = 24000) -> str:
    lines: list[str] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            role = "老板"
        elif isinstance(m, AIMessage):
            role = "AI店长"
        elif isinstance(m, ToolMessage):
            role = f"工具结果({getattr(m, 'name', '') or 'tool'})"
        else:
            role = m.__class__.__name__
        content = extract_text_content(getattr(m, "content", "")).strip()
        if isinstance(m, AIMessage) and (m.tool_calls or []):
            tc_names = ", ".join(str(tc.get("name", "")) for tc in m.tool_calls)
            content = f"[调用工具: {tc_names}] {content}".strip()
        if len(content) > 600:
            content = content[:600] + "…"
        lines.append(f"{role}: {content}")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        joined = joined[-max_chars:]
    return joined


def _fallback_rule_summary(older_msgs: list[BaseMessage]) -> str:
    snippets: list[str] = []
    for m in older_msgs[-20:]:
        if isinstance(m, HumanMessage):
            snippets.append(f"• 老板曾指令：{extract_text_content(m.content).strip()[:120]}")
        elif isinstance(m, AIMessage):
            txt = extract_text_content(m.content).strip()
            if txt:
                snippets.append(f"• 已处理：{txt[:140]}")
    if not snippets:
        return "早期对话已压缩（无显著待办）。"
    return "【早期上下文压缩摘要】\n" + "\n".join(snippets[-10:])


def _parse_compaction_json(raw: str) -> tuple[str, list[dict[str, Any]]]:
    cleaned = strip_thinking_only(raw)
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                summary = str(obj.get("summary") or "").strip()
                mems = obj.get("durable_memories") or []
                valid_mems = [x for x in mems if isinstance(x, dict) and x.get("title") and x.get("content")]
                if summary:
                    return summary, valid_mems[:4]
        except Exception:
            pass
    return cleaned.strip(), []


COMPACT_SYSTEM_PROMPT = """你是微信小店 AI 店长的上下文压缩与长期记忆提炼器。
请把以下早期对话压缩成一段高密度、零废话的 JSON（严格只输出 JSON 对象）：
{
  "summary": "用分条中文保留所有关键事实：已执行的商品ID/订单号/审批单号/客户名与操作结果、当前未完成事项与待跟进项。不超过 500 字。",
  "durable_memories": [
    {"category": "preference|rule|decision|note", "title": "简短标题", "content": "值得跨会话长期记住的老板偏好/规则/关键结论", "importance": 3}
  ]
}
如果没有值得跨会话长期记住的新规则/偏好，durable_memories 返回空数组 []。"""


class ContextCompactor:
    """商家 Boss Agent 上下文占用监控、95% 自动压缩与手动「压缩」引擎。"""

    def should_auto_compact(
        self,
        messages: list[BaseMessage],
        *,
        context_window: int,
        threshold: float = 0.95,
        last_prompt_tokens: int = 0,
        system_prompt: str = "",
        tool_schemas: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, int, float]:
        win = max(4096, int(context_window or 196608))
        est = estimate_messages_tokens(messages, system_prompt=system_prompt, tool_schemas=tool_schemas)
        effective = max(est, int(last_prompt_tokens or 0))
        ratio = effective / float(win)
        return ratio >= float(threshold), effective, round(ratio * 100.0, 1)

    async def compact_messages(
        self,
        older_msgs: list[BaseMessage],
        *,
        kept_msgs: list[BaseMessage] | None = None,
        context_window: int = 196608,
        chat_model: Any = None,
        staff_memory: StaffRagMemoryStore | None = None,
        staff_id: str = "admin",
        reason: str = "",
    ) -> dict[str, Any]:
        kept = list(kept_msgs or [])
        before_tokens = estimate_messages_tokens(list(older_msgs) + kept)
        summary_text = ""
        distilled_raw: list[dict[str, Any]] = []

        if chat_model is not None and older_msgs:
            transcript = _format_messages_for_summary(older_msgs)
            prompt = [
                HumanMessage(
                    content=f"{COMPACT_SYSTEM_PROMPT}\n\n压缩触发原因：{reason or '上下文管理'}\n\n【待压缩对话】\n{transcript}"
                )
            ]
            try:
                ai_msg = await invoke_llm_with_retry(chat_model, prompt, max_attempts=2)
                summary_text, distilled_raw = _parse_compaction_json(extract_text_content(ai_msg.content))
            except Exception:
                summary_text = ""

        if not summary_text:
            summary_text = _fallback_rule_summary(older_msgs)

        distilled_saved: list[dict[str, Any]] = []
        if staff_memory is not None and distilled_raw:
            for item in distilled_raw:
                saved = staff_memory.save_memory(
                    staff_id,
                    category=str(item.get("category") or "note"),
                    title=str(item.get("title") or ""),
                    content=str(item.get("content") or ""),
                    importance=int(item.get("importance") or 3),
                    source="compaction",
                )
                if saved:
                    distilled_saved.append(saved)

        summary_msg_content = f"【上下文压缩摘要】\n{summary_text}" if not summary_text.startswith("【") else summary_text
        after_tokens = estimate_messages_tokens([AIMessage(content=summary_msg_content), *kept])
        win = max(4096, int(context_window or 196608))

        return {
            "summary_text": summary_msg_content,
            "distilled_memories": distilled_saved,
            "older_count": len(older_msgs),
            "kept_count": len(kept),
            "before_tokens": before_tokens,
            "after_tokens": after_tokens,
            "before_pct": round((before_tokens / float(win)) * 100.0, 1),
            "after_pct": round((after_tokens / float(win)) * 100.0, 1),
            "context_window": win,
        }
