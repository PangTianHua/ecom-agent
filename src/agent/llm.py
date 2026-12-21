from __future__ import annotations

import asyncio
import json
import random
import re
from typing import Any

import httpx
import openai
from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI


def strip_thinking_only(text: str) -> str:
    """仅剥离推理模型的 <think>...</think> 思考过程，保留 Markdown 粗体、标题与表格供飞书/Web 富文本渲染"""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def strip_thinking_tags(text: str) -> str:
    """剥离推理模型（如 MiniMax-M3）可能输出的 <think>...</think> 内部思考过程，并清理微信不支持的 Markdown 星号"""
    if not text:
        return ""
    cleaned = strip_thinking_only(text)
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"^\s*#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    return cleaned.strip()


def extract_text_content(content: Any) -> str:
    """兼容 LangChain 字符串或 content_blocks 列表格式"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content or "")


def _try_repair_json_args(raw: str) -> dict[str, Any] | None:
    """对国产模型偶发畸形 JSON 参数做轻量容错修复（单引号、尾逗号、未闭合花括号）"""
    if not raw or not isinstance(raw, str):
        return {}
    text = raw.strip()
    if not text:
        return {}
    candidates = [
        text,
        re.sub(r",\s*([}\]])", r"\1", text),
        text.replace("'", '"'),
        re.sub(r",\s*([}\]])", r"\1", text.replace("'", '"')),
    ]
    if text.startswith("{") and not text.endswith("}"):
        candidates.append(text + "}")
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def repair_invalid_tool_calls(ai_msg: AIMessage) -> AIMessage:
    """
    对应 langchain-dev-guide 最佳实践：
    若模型输出畸形参数被 LangChain 放入 invalid_tool_calls，尝试修复并晋升回 tool_calls，避免工具静默失效。
    """
    invalid = getattr(ai_msg, "invalid_tool_calls", None) or []
    if not invalid:
        return ai_msg

    repaired_calls = list(ai_msg.tool_calls or [])
    still_invalid = []
    for item in invalid:
        name = item.get("name", "")
        raw_args = item.get("args", "")
        parsed = _try_repair_json_args(raw_args) if isinstance(raw_args, str) else (raw_args if isinstance(raw_args, dict) else None)
        if name and parsed is not None:
            repaired_calls.append(
                {
                    "name": name,
                    "args": parsed,
                    "id": item.get("id") or f"repaired_{len(repaired_calls)}",
                    "type": "tool_call",
                }
            )
        else:
            still_invalid.append(item)

    if len(repaired_calls) == len(ai_msg.tool_calls or []):
        return ai_msg

    return ai_msg.model_copy(
        update={
            "tool_calls": repaired_calls,
            "invalid_tool_calls": still_invalid,
        }
    )


class ChatOpenAICompatible(ChatOpenAI):
    """
    遵循 langchain-dev-guide 的 OpenAI 兼容国产推理模型适配器（MiniMax / DeepSeek / Qwen）：
    1. 自动剔除空的 tools: [] 与冗余 tool_choice，避免部分厂商接口报 400；
    2. 兼容 reasoning_content 与内联 <think> 思考过程；
    3. 配合 repair_invalid_tool_calls 与指数退避重试，保障线上稳定性。
    """

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if "tools" in payload and not payload["tools"]:
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
        return payload


def build_chat_model(
    *,
    api_key: str,
    base_url: str,
    model: str,
    temperature: float = 0.15,
    max_tokens: int = 4096,
    timeout: float = 45.0,
) -> ChatOpenAICompatible:
    return ChatOpenAICompatible(
        model=model,
        api_key=api_key,
        base_url=base_url.rstrip("/"),
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=0,  # 由外层可控异步退避重试统一接管
    )


async def invoke_llm_with_retry(
    runnable: Any,
    messages: list[BaseMessage],
    *,
    max_attempts: int = 4,
) -> AIMessage:
    """针对 429 突发限流与公网/TLS 瞬时抖动（BAD_RECORD_MAC / EOF / 5xx）自动带抖动指数退避重试"""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            resp = await runnable.ainvoke(messages)
            if isinstance(resp, AIMessage):
                return repair_invalid_tool_calls(resp)
            return AIMessage(content=extract_text_content(resp))
        except openai.RateLimitError as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                delay = (1.2 * (2**attempt)) + random.uniform(0.1, 0.4)
                await asyncio.sleep(min(delay, 6.0))
                continue
            raise
        except (
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
            httpx.HTTPError,
            OSError,
            TimeoutError,
            ConnectionError,
        ) as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                await asyncio.sleep(0.5 * (attempt + 1) + random.uniform(0.05, 0.2))
                continue
            raise
    raise last_exc or RuntimeError("LLM 请求失败")


def extract_token_usage(ai_msg: AIMessage) -> dict[str, int]:
    """统一提取 LangChain usage_metadata / response_metadata 中的 Token 统计"""
    meta = getattr(ai_msg, "usage_metadata", None) or {}
    if meta:
        prompt = int(meta.get("input_tokens", 0) or 0)
        completion = int(meta.get("output_tokens", 0) or 0)
        total = int(meta.get("total_tokens", 0) or (prompt + completion))
        return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}

    resp_meta = getattr(ai_msg, "response_metadata", None) or {}
    token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
    prompt = int(token_usage.get("prompt_tokens", 0) or 0)
    completion = int(token_usage.get("completion_tokens", 0) or 0)
    total = int(token_usage.get("total_tokens", 0) or (prompt + completion))
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}
