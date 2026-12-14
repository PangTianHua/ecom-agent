from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import ipaddress
import platform
import shutil
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx

if TYPE_CHECKING:
    from src.feishu_bot import FeishuAppBot


def _sign_feishu_webhook(timestamp: str, secret: str) -> str:
    """飞书自定义机器人官方 HMAC-SHA256 签名校验算法"""
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    digest = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def _detect_webhook_channel(url: str) -> str:
    if not url:
        return "unconfigured"
    host = (urlparse(url).hostname or "").lower()
    if "feishu.cn" in host or "larksuite.com" in host:
        return "feishu"
    if "qyapi.weixin.qq.com" in host:
        return "wecom"
    if "oapi.dingtalk.com" in host:
        return "dingtalk"
    if "ftqq.com" in host:
        return "serverchan"
    return "generic"


def _is_safe_webhook_url(url: str) -> bool:
    """防 SSRF：仅允许公网 HTTPS Webhook（阻断 localhost / 内网私段 / 非 http(s) 协议）"""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass
    return True


class StaffNotifier:
    """
    后台人工客服三层立体提醒中的后端两层：
    - Layer 1：Web 工作台差异化提示音（Web Audio 双音/三连审批和弦）+ 桌面通知（前端实现）
    - Layer 2：macOS 本机系统提示音（afplay）+ 系统通知横幅（osascript），浏览器切后台或关闭也能听见
    - Layer 3：手机端多平台 Webhook 强提醒（自动识别飞书卡片 / 企业微信 Markdown / 钉钉 Markdown / Server酱 / 通用 JSON）
    """

    def __init__(
        self,
        *,
        enable_local_os_notify: bool = True,
        alert_webhook_url: str = "",
        alert_webhook_secret: str = "",
        feishu_bot: FeishuAppBot | None = None,
    ) -> None:
        self.enable_local_os_notify = enable_local_os_notify
        self.alert_webhook_url = alert_webhook_url.strip()
        self.alert_webhook_secret = alert_webhook_secret.strip()
        self.feishu_bot = feishu_bot
        self._is_macos = platform.system() == "Darwin"

    @property
    def webhook_channel(self) -> str:
        return _detect_webhook_channel(self.alert_webhook_url)

    def get_status(self) -> dict[str, Any]:
        """返回不含任何密钥的脱敏提醒通道状态"""
        host = ""
        if self.alert_webhook_url:
            try:
                host = urlparse(self.alert_webhook_url).hostname or ""
            except Exception:
                host = ""
        return {
            "local_os_notify": self.enable_local_os_notify and self._is_macos,
            "webhook_configured": bool(self.alert_webhook_url),
            "webhook_channel": self.webhook_channel,
            "webhook_host": host,
            "webhook_signed": bool(self.alert_webhook_secret),
            "feishu_app": self.feishu_bot.get_status() if self.feishu_bot else {"enabled": False},
        }

    async def notify_approval_required(
        self,
        *,
        buyer_label: str,
        summary: str,
        approval_id: int,
        amount: float = 0.0,
        buyer_id: str = "",
    ) -> None:
        title = f"微信小店客服 · 高危退款待审批 (#{approval_id})"
        body = f"{buyer_label}：{summary}" if buyer_label not in summary else summary
        await self._dispatch(
            kind="approval",
            title=title,
            body=body,
            sound_file="/System/Library/Sounds/Glass.aiff",
            extra={"approval_id": approval_id, "amount": amount, "buyer": buyer_label, "buyer_id": buyer_id},
        )

    async def notify_handoff_required(
        self,
        *,
        buyer_label: str,
        reason: str,
        buyer_id: str = "",
        buyer_text: str = "",
    ) -> None:
        title = "微信小店买家请求人工接管"
        body = f"**客户**：{buyer_label}\n**原因**：{reason or '等待人工回复'}"
        if buyer_text:
            body += f"\n**买家消息**：{buyer_text[:300]}"
        await self._dispatch(
            kind="handoff",
            title=title,
            body=body,
            sound_file="/System/Library/Sounds/Ping.aiff",
            extra={"buyer": buyer_label, "reason": reason, "buyer_id": buyer_id},
        )

    async def notify_handoff_buyer_message(
        self,
        *,
        buyer_id: str,
        buyer_label: str,
        text: str,
    ) -> None:
        """人工接管期间，将微信买家发来的每条新消息实时转发到飞书，支持直接引用回复直达微信"""
        title = f"微信买家新消息 · {buyer_label}"
        body = f"**买家说**：\n{text[:600]}"
        tasks = []
        if self.feishu_bot and self.feishu_bot.enabled:
            tasks.append(
                self.feishu_bot.send_alert_card(
                    kind="buyer_msg",
                    title=title,
                    body=body,
                    extra={"buyer": buyer_label, "buyer_id": buyer_id},
                )
            )
        if self.alert_webhook_url:
            tasks.append(
                self._send_webhook(
                    "buyer_msg",
                    title,
                    f"{buyer_label}：{text[:300]}",
                    {"buyer": buyer_label, "buyer_id": buyer_id},
                    target_url=self.alert_webhook_url,
                )
            )
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def notify_ops_event(
        self,
        *,
        kind: str = "ops_info",
        title: str,
        body: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """推送微信小店主动运营事件（商品审核结果、平台异常下架、纠纷投诉、待处理售后）"""
        sound = "/System/Library/Sounds/Glass.aiff" if kind == "ops_alert" else "/System/Library/Sounds/Ping.aiff"
        await self._dispatch(
            kind=kind,
            title=title,
            body=body,
            sound_file=sound,
            extra=extra or {},
        )

    async def send_test_notification(self) -> dict[str, Any]:
        """在工作台一键发送测试提醒（同时验证本机提示音、Webhook 与飞书自研应用私聊卡片）"""
        title = "微信小店客服 · 提醒通道测试"
        body = "这是一条来自智能客服工作台的测试强提醒。大额退款审批与买家转人工都会第一时间推送至此。"
        result: dict[str, Any] = {
            "local_os_sent": False,
            "webhook_configured": bool(self.alert_webhook_url),
            "webhook_channel": self.webhook_channel,
            "webhook_ok": False,
            "webhook_status_code": 0,
            "webhook_error": "",
            "feishu_app_configured": bool(self.feishu_bot and self.feishu_bot.enabled),
            "feishu_app_ok": False,
            "feishu_app_error": "",
        }
        if self.enable_local_os_notify and self._is_macos:
            await self._send_macos_alert(title, body, "/System/Library/Sounds/Glass.aiff")
            result["local_os_sent"] = True
        if self.alert_webhook_url:
            ok, code, err = await self._send_webhook(
                "test", title, body, {"source": "workbench_test"}, target_url=self.alert_webhook_url
            )
            result["webhook_ok"] = ok
            result["webhook_status_code"] = code
            result["webhook_error"] = err
        if self.feishu_bot and self.feishu_bot.enabled:
            f_ok, _f_code, f_err = await self.feishu_bot.send_alert_card(
                kind="test", title=title, body=body, extra={"source": "workbench_test"}
            )
            result["feishu_app_ok"] = f_ok
            result["feishu_app_error"] = f_err
        return result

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
            tasks.append(self._send_webhook(kind, title, body, extra, target_url=self.alert_webhook_url))
        if self.feishu_bot and self.feishu_bot.enabled:
            tasks.append(self.feishu_bot.send_alert_card(kind=kind, title=title, body=body, extra=extra))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def notify_ops_event(
        self,
        *,
        kind: str = "ops_info",
        title: str,
        body: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """推送微信小店主动运营事件（商品审核结果、平台异常下架、纠纷投诉、待处理售后）"""
        sound = "/System/Library/Sounds/Glass.aiff" if kind == "ops_alert" else "/System/Library/Sounds/Ping.aiff"
        await self._dispatch(
            kind=kind,
            title=title,
            body=body,
            sound_file=sound,
            extra=extra or {},
        )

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

    def build_webhook_request(
        self,
        *,
        channel: str,
        kind: str,
        title: str,
        body: str,
        extra: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """按目标平台自动组装最佳富文本/卡片协议（返回 ('json'|'form', payload)）"""
        emoji_map = {
            "approval": "💰",
            "ops_alert": "🚨",
            "handoff": "🙋",
            "ops_ok": "✅",
            "ops_info": "📢",
        }
        template_map = {
            "approval": "red",
            "ops_alert": "red",
            "handoff": "orange",
            "ops_ok": "green",
            "ops_info": "blue",
        }
        emoji = emoji_map.get(kind, "🔔")
        header_template = template_map.get(kind, "blue")
        md_lines = [f"**{emoji} {title}**", "", body]
        if extra.get("amount"):
            md_lines.append(f"- 涉及金额：¥{float(extra['amount']):.2f}")
        if extra.get("approval_id"):
            md_lines.append(f"- 审批工单：#{extra['approval_id']}")
        md_text = "\n".join(md_lines)

        if channel == "feishu":
            payload: dict[str, Any] = {
                "msg_type": "interactive",
                "card": {
                    "header": {
                        "title": {"tag": "plain_text", "content": f"{emoji} {title}"},
                        "template": header_template,
                    },
                    "elements": [
                        {"tag": "markdown", "content": md_text},
                    ],
                },
            }
            if self.alert_webhook_secret:
                ts = str(int(time.time()))
                payload["timestamp"] = ts
                payload["sign"] = _sign_feishu_webhook(ts, self.alert_webhook_secret)
            return ("json", payload)
        if channel == "wecom":
            return (
                "json",
                {
                    "msgtype": "markdown",
                    "markdown": {"content": md_text},
                },
            )
        if channel == "dingtalk":
            return (
                "json",
                {
                    "msgtype": "markdown",
                    "markdown": {"title": f"{emoji} {title}", "text": md_text},
                },
            )
        if channel == "serverchan":
            return ("form", {"title": f"{emoji} {title}", "desp": md_text})

        return (
            "json",
            {
                "msg_type": "text",
                "msgtype": "text",
                "kind": kind,
                "title": title,
                "content": {"text": f"{emoji} 【{title}】\n{body}"},
                "text": {"content": f"{emoji} 【{title}】\n{body}"},
                "extra": extra,
            },
        )

    async def _send_webhook(
        self,
        kind: str,
        title: str,
        body: str,
        extra: dict[str, Any],
        *,
        target_url: str,
    ) -> tuple[bool, int, str]:
        """外部机器人 Webhook 推送（自动适配飞书/企业微信/钉钉/Server酱/通用 JSON）"""
        if not _is_safe_webhook_url(target_url):
            return False, 0, "Webhook URL 必须是公网 HTTPS 地址"
        channel = _detect_webhook_channel(target_url)
        mode, payload = self.build_webhook_request(
            channel=channel, kind=kind, title=title, body=body, extra=extra
        )
        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                if mode == "form":
                    resp = await client.post(target_url, data=payload)
                else:
                    resp = await client.post(target_url, json=payload)
                ok = 200 <= resp.status_code < 300
                return ok, resp.status_code, "" if ok else resp.text[:160]
        except Exception as exc:
            return False, 0, str(exc)[:160]
