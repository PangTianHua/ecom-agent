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

    async def classify_staff_image(
        self,
        *,
        image_bytes: bytes,
        mime_type: str = "",
    ) -> dict[str, Any]:
        """
        为飞书管理员发送的图片做智能分流：
        - product_photo：商品白底图/实拍图/细节图 -> 自动上传微信商品图床暂存；
        - audit_screenshot：微信后台审核失败/驳回/违规截图 -> 交给 Boss LLM 诊断整改；
        - buyer_issue_screenshot：买家聊天/破损/投诉凭证截图 -> 交给 Boss LLM 分析处理；
        - general_screenshot：其他数据报表/竞品/界面截图 -> 交给 Boss LLM 解读。
        """
        fallback = {"image_kind": "product_photo", "summary": "", "extracted_text": ""}
        if not self.enabled or not image_bytes or len(image_bytes) > self.MAX_IMAGE_BYTES:
            return fallback

        import json
        import re

        real_mime = mime_type or detect_image_mime(image_bytes)
        b64 = base64.b64encode(image_bytes).decode("ascii")
        prompt = (
            "你是微信小店商家管理员的视觉分流器。请严格输出 JSON 对象：\n"
            '{"image_kind": "product_photo|audit_screenshot|buyer_issue_screenshot|general_screenshot", '
            '"summary": "60字以内概括图片内容", '
            '"extracted_text": "提取图中关键文字（如商品ID、驳回原因、订单号、金额、报错信息；若是纯商品实拍图则留空）"}\n'
            "判断规则：商品实拍/白底/详情主图选 product_photo；后台审核驳回/违规提示截图选 audit_screenshot；"
            "买家聊天/包裹破损/退款凭证选 buyer_issue_screenshot；其他网页/表格/报表截图选 general_screenshot。"
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 600,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{real_mime};base64,{b64}"}},
                    ],
                }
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
            raw = str(((choices[0].get("message") or {}).get("content")) if choices else "").strip()
            cleaned = strip_thinking_tags(raw)
            m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    kind = str(parsed.get("image_kind") or "product_photo").strip()
                    if kind not in ("product_photo", "audit_screenshot", "buyer_issue_screenshot", "general_screenshot"):
                        kind = "general_screenshot"
                    return {
                        "image_kind": kind,
                        "summary": str(parsed.get("summary") or "").strip()[:200],
                        "extracted_text": str(parsed.get("extracted_text") or "").strip()[:600],
                    }
        except Exception:
            pass
        return fallback
