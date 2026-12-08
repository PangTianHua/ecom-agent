from __future__ import annotations

import asyncio
import platform
import shutil
from typing import Any

import httpx


class StaffNotifier:
    """
    后台人工客服三层立体提醒中的后端两层：
    - Layer 1：Web 工作台差异化提示音（Web Audio 双音/三连审批和弦）+ 桌面通知 + 30s 温和复响（前端实现）
    - Layer 2：macOS 本机系统提示音（afplay）+ 系统通知横幅（osascript），浏览器切后台或关闭也能听见
    - Layer 3：外部 Webhook 推送扩展位（兼容飞书 / 企业微信 / 钉钉 / Server酱）
    """

    def __init__(
        self,
        *,
        enable_local_os_notify: bool = True,
        alert_webhook_url: str = "",
    ) -> None:
        self.enable_local_os_notify = enable_local_os_notify
        self.alert_webhook_url = alert_webhook_url.strip()
        self._is_macos = platform.system() == "Darwin"

    async def notify_approval_required(
        self,
        *,
        buyer_label: str,
        summary: str,
        approval_id: int,
        amount: float = 0.0,
    ) -> None:
        title = f"高危退款待审批 (#{approval_id})"
        body = f"{buyer_label}：{summary}" if buyer_label not in summary else summary
        await self._dispatch(
            kind="approval",
            title=title,
            body=body,
            sound_file="/System/Library/Sounds/Glass.aiff",
            extra={"approval_id": approval_id, "amount": amount, "buyer": buyer_label},
        )

    async def notify_handoff_required(
        self,
        *,
        buyer_label: str,
        reason: str,
    ) -> None:
        title = "微信小店买家请求人工接管"
        body = f"{buyer_label}：{reason or '等待人工回复'}"
        await self._dispatch(
            kind="handoff",
            title=title,
            body=body,
            sound_file="/System/Library/Sounds/Ping.aiff",
            extra={"buyer": buyer_label, "reason": reason},
        )

    async def _dispatch(
        self,
        *,
        kind: str,
        title: str,
        body: str,
        sound_file: str,
        extra: dict[str, Any],
    ) -> None:
        tasks = []
        if self.enable_local_os_notify and self._is_macos:
            tasks.append(self._send_macos_alert(title, body, sound_file))
        if self.alert_webhook_url:
            tasks.append(self._send_webhook(kind, title, body, extra))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _send_macos_alert(self, title: str, body: str, sound_file: str) -> None:
        """非阻塞触发 macOS 系统提示音与右上角横幅（任何环境异常静默吞掉，绝不影响主流程）"""
        try:
            if shutil.which("afplay"):
                proc_sound = await asyncio.create_subprocess_exec(
                    "afplay",
                    sound_file,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                asyncio.create_task(proc_sound.wait())

            if shutil.which("osascript"):
                safe_title = title.replace("\r", " ").replace("\n", " ")[:60]
                safe_body = body.replace("\r", " ").replace("\n", " ")[:140]
                # 使用 argv 参数传递，彻底杜绝 AppleScript 字符串插值注入
                proc_msg = await asyncio.create_subprocess_exec(
                    "osascript",
                    "-e",
                    "on run argv",
                    "-e",
                    "display notification (item 1 of argv) with title (item 2 of argv)",
                    "-e",
                    "end run",
                    "--",
                    safe_body,
                    safe_title,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                asyncio.create_task(proc_msg.wait())
        except Exception:
            return

    async def _send_webhook(
        self,
        kind: str,
        title: str,
        body: str,
        extra: dict[str, Any],
    ) -> None:
        """外部机器人 Webhook 推送（兼容常见 JSON 文本协议）"""
        payload = {
            "msg_type": "text",
            "msgtype": "text",
            "kind": kind,
            "title": title,
            "content": {"text": f"【{title}】\n{body}"},
            "text": {"content": f"【{title}】\n{body}"},
            "extra": extra,
        }
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(self.alert_webhook_url, json=payload)
        except Exception:
            return
