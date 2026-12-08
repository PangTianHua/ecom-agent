from __future__ import annotations

import asyncio
import base64
from typing import Any

import httpx

from src.agent.llm import strip_thinking_tags
from src.agent.sandbox import redact_pii_text


VISION_SYSTEM_PROMPT = (
    "你是电商智能客服的视觉辅助模块。请用 80 字以内客观、简洁地用中文描述图片中的关键业务信息："
    "例如商品外观/包装破损位置/污渍瑕疵/尺码吊牌/房屋保洁环境或物流面单状态。"
    "严禁编造价格或订单号，严禁输出图片中出现的手机号、身份证号或精确门牌号。"
)


def detect_image_mime(data: bytes, fallback: str = "image/jpeg") -> str:
    """按文件头魔数自动识别 PNG / JPEG / WebP / GIF，避免硬编码 image/jpeg 导致解析异常"""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return fallback


class ImageAnalyzer:
    """
    多模态视觉理解组件（默认自动复用主模型 MiniMax-M3 原生多模态能力，也支持独立配置其他 Vision 模型）。
    - 自动按文件头检测 MIME 类型；
    - 针对 429 与瞬时网络抖动自动重试 1 次，并返回结构化错误信息便于审计观测。
    """

    MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5MB 安全上限

    def __init__(
        self,
        *,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        timeout_s: float = 20.0,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.timeout_s = timeout_s

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    async def analyze_with_meta(
        self,
        *,
        pic_url: str = "",
        image_bytes: bytes | None = None,
        mime_type: str = "",
        user_hint: str = "",
    ) -> tuple[str, str]:
        """返回 (视觉摘要, 错误原因)；成功时错误原因为空串"""
        if not self.enabled:
            return "", "vision_disabled"

        image_source = ""
        if image_bytes:
            if len(image_bytes) > self.MAX_IMAGE_BYTES:
                return "", "image_too_large"
            real_mime = mime_type or detect_image_mime(image_bytes)
            b64 = base64.b64encode(image_bytes).decode("ascii")
            image_source = f"data:{real_mime};base64,{b64}"
        elif pic_url and pic_url.startswith(("http://", "https://")):
            image_source = pic_url
        else:
            return "", "no_image_source"

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 800,
            "messages": [
                {"role": "system", "content": VISION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"买家补充说明：{user_hint or '无'}。请直接用中文概括图片关键内容。"},
                        {"type": "image_url", "image_url": {"url": image_source}},
                    ],
                },
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_err = ""
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                    if resp.status_code == 429 and attempt == 0:
                        await asyncio.sleep(1.5)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    return "", "empty_choices"
                raw = str((choices[0].get("message") or {}).get("content") or "").strip()
                cleaned = strip_thinking_tags(raw)
                safe_summary, _ = redact_pii_text(cleaned)
                return safe_summary[:240], ""
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:140]}"
                if attempt == 0:
                    await asyncio.sleep(0.8)
                    continue
        return "", last_err

    async def analyze(
        self,
        *,
        pic_url: str = "",
        image_bytes: bytes | None = None,
        mime_type: str = "",
        user_hint: str = "",
    ) -> str:
        summary, _ = await self.analyze_with_meta(
            pic_url=pic_url,
            image_bytes=image_bytes,
            mime_type=mime_type,
            user_hint=user_hint,
        )
        return summary
