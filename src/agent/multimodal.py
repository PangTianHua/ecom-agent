from __future__ import annotations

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


class ImageAnalyzer:
    """
    多模态视觉理解组件（默认自动复用主模型 MiniMax-M3 原生多模态能力，也支持独立配置其他 OpenAI 兼容 Vision 模型）。
    - 已启用时：对买家发来的商品破损图、尺码图、保洁房屋照片做客观视觉提取并剥离 <think> 标签；
    - 未启用或接口超时时：返回空字符串，图内自动走友好的业务引导降级话术，绝不阻塞主流程。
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

    async def analyze(
        self,
        *,
        pic_url: str = "",
        image_bytes: bytes | None = None,
        mime_type: str = "image/jpeg",
        user_hint: str = "",
    ) -> str:
        if not self.enabled:
            return ""

        image_source = ""
        if image_bytes:
            if len(image_bytes) > self.MAX_IMAGE_BYTES:
                return ""
            b64 = base64.b64encode(image_bytes).decode("ascii")
            image_source = f"data:{mime_type};base64,{b64}"
        elif pic_url and pic_url.startswith(("http://", "https://")):
            image_source = pic_url
        else:
            return ""

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 800,  # 给 MiniMax-M3 等推理多模态模型留足 <think> + 简洁中文结论空间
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

        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return ""
            raw = str((choices[0].get("message") or {}).get("content") or "").strip()
            cleaned = strip_thinking_tags(raw)
            safe_summary, _ = redact_pii_text(cleaned)
            return safe_summary[:240]
        except Exception:
            return ""
