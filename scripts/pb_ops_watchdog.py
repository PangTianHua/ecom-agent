#!/usr/bin/env python3
"""
pb-server 7x24 运维看门狗脚本（由 launchd 每 5 分钟自动触发）：
1. 监测 cpolar 免费隧道公网域名是否漂移 -> 变更瞬间推飞书高优卡片（附可直接复制的新微信回调 URL）
2. 监测本机 :18765（客服后端）与 :18766（Qwen3 嵌入服务）存活状态 -> 异常时限频推飞书告警
3. 每日执行一次 SQLite 在线一致性快照备份（保留最近 14 天，零锁库风险）
4. 对超过 5MB 的 launchd 日志执行 copytruncate 安全轮转（不破坏已打开文件描述符）
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import load_settings
from src.feishu_bot import FeishuAppBot
from src.storage import Storage

CPOLAR_URL_RE = re.compile(r"Tunnel established at (https://[^\s\"']+)")
LOG_ROTATE_BYTES = 5 * 1024 * 1024  # 5 MiB
BACKUP_KEEP_DAYS = 14
ALERT_COOLDOWN_SECONDS = 1800  # 同类宕机告警 30 分钟冷却，避免刷屏


def detect_current_cpolar_https_url(log_path: Path, api_url: str = "http://127.0.0.1:4040/api/tunnels") -> str:
    """优先从 cpolar 本地 API 读取当前 HTTPS 隧道地址，失败则回退解析 cpolar.out.log"""
    try:
        with httpx.Client(timeout=2.5, trust_env=False) as client:
            resp = client.get(api_url)
            if resp.status_code == 200:
                tunnels = resp.json().get("tunnels") or []
                for t in tunnels:
                    pub = str(t.get("public_url") or "").strip()
                    if pub.startswith("https://"):
                        return pub.rstrip("/")
    except Exception:
        pass

    if log_path.exists():
        try:
            text = log_path.read_text(encoding="utf-8", errors="ignore")
            matches = CPOLAR_URL_RE.findall(text)
            if matches:
                return matches[-1].rstrip("/")
        except Exception:
            pass
    return ""


def check_cpolar_url_drift(
    *,
    log_path: Path,
    state_file: Path,
    notify_fn: Any = None,
    api_url: str = "http://127.0.0.1:4040/api/tunnels",
) -> dict[str, Any]:
    current = detect_current_cpolar_https_url(log_path, api_url=api_url)
    previous = state_file.read_text(encoding="utf-8").strip() if state_file.exists() else ""

    if not current:
        return {"status": "missing", "current": "", "previous": previous, "changed": False}

    state_file.parent.mkdir(parents=True, exist_ok=True)
    if not previous:
        state_file.write_text(current + "\n", encoding="utf-8")
        return {"status": "initialized", "current": current, "previous": "", "changed": False}

    if current != previous:
        state_file.write_text(current + "\n", encoding="utf-8")
        if callable(notify_fn):
            notify_fn(
                title="⚠️ 微信小店回调域名已变更（请立即更新）",
                body=(
                    f"检测到 `pb-server` 上的 cpolar 隧道域名发生了变更：\n"
                    f"- **旧域名**：{previous}\n"
                    f"- **新回调地址（直接复制粘贴到微信小店后台）**：\n"
                    f"  {current}/webhook/wechat\n\n"
                    f"路径：微信小店后台 → 服务市场 → 经营工具 → 自研 → 消息推送 URL"
                ),
            )
        return {"status": "changed", "current": current, "previous": previous, "changed": True}

    return {"status": "unchanged", "current": current, "previous": previous, "changed": False}


def backup_sqlite_daily(data_dir: Path, backups_root: Path, *, keep_days: int = BACKUP_KEEP_DAYS) -> dict[str, Any]:
    today = datetime.now().strftime("%Y-%m-%d")
    day_dir = backups_root / today
    if day_dir.exists() and any(day_dir.glob("*.db")):
        return {"status": "already_backed_up", "dir": str(day_dir), "files": 0}

    tmp_dir = backups_root / f".tmp_{today}_{int(time.time())}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    backed = 0
    try:
        for db_file in sorted(data_dir.glob("*.db")):
            dst = tmp_dir / db_file.name
            src_conn = sqlite3.connect(str(db_file), timeout=10)
            dst_conn = sqlite3.connect(str(dst))
            try:
                with dst_conn:
                    src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
                src_conn.close()
            backed += 1

        for json_file in sorted(data_dir.glob("*.json")):
            shutil.copy2(json_file, tmp_dir / json_file.name)
            backed += 1

        if day_dir.exists():
            shutil.rmtree(day_dir)
        tmp_dir.rename(day_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    # 清理超过保留天数的旧备份
    cutoff = (datetime.now() - timedelta(days=max(1, keep_days))).strftime("%Y-%m-%d")
    pruned = 0
    for item in backups_root.iterdir():
        if item.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", item.name) and item.name < cutoff:
            shutil.rmtree(item, ignore_errors=True)
            pruned += 1

    return {"status": "backed_up", "dir": str(day_dir), "files": backed, "pruned": pruned}


def rotate_logs_copytruncate(logs_dir: Path, *, max_bytes: int = LOG_ROTATE_BYTES) -> list[str]:
    rotated: list[str] = []
    if not logs_dir.exists():
        return rotated
    for log_file in sorted(logs_dir.glob("*.log")):
        try:
            size = log_file.stat().st_size
            if size <= max_bytes:
                continue
            backup_path = log_file.with_suffix(".log.1")
            shutil.copy2(log_file, backup_path)
            with open(log_file, "r+b") as fp:
                fp.truncate(0)
            rotated.append(log_file.name)
        except Exception:
            continue
    return rotated


def check_local_services_health(
    *,
    agent_url: str = "http://127.0.0.1:18765/health",
    embed_url: str = "http://127.0.0.1:18766/health",
    cooldown_file: Path,
    notify_fn: Any = None,
) -> dict[str, bool]:
    results: dict[str, bool] = {}
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        for name, url in (("ecom-agent(:18765)", agent_url), ("embed-server(:18766)", embed_url)):
            try:
                r = client.get(url)
                results[name] = r.status_code == 200
            except Exception:
                results[name] = False

    down = [k for k, ok in results.items() if not ok]
    if down and callable(notify_fn):
        last_ts = 0.0
        if cooldown_file.exists():
            try:
                last_ts = float(cooldown_file.read_text(encoding="utf-8").strip() or "0")
            except Exception:
                last_ts = 0.0
        now = time.time()
        if now - last_ts >= ALERT_COOLDOWN_SECONDS:
            cooldown_file.parent.mkdir(parents=True, exist_ok=True)
            cooldown_file.write_text(str(now), encoding="utf-8")
            notify_fn(
                title="🚨 pb-server 本地服务健康异常",
                body=(
                    f"看门狗检测到以下服务无响应：**{'、'.join(down)}**\n"
                    f"时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"排查：`ssh pb 'launchctl list | grep com.pangbo'`"
                ),
            )
    elif not down and cooldown_file.exists():
        try:
            cooldown_file.unlink()
        except Exception:
            pass
    return results


def main() -> None:
    settings = load_settings()
    storage = Storage(settings.db_path)
    feishu = FeishuAppBot(
        app_id=settings.feishu_app_id,
        app_secret=settings.feishu_app_secret,
        storage=storage,
        default_receive_id=settings.feishu_receive_id,
    )

    def _send_feishu_alert(title: str, body: str) -> None:
        if not feishu.enabled:
            return
        rid, rtype = feishu.get_receive_target()
        if not rid:
            return
        feishu._send_card_sync(
            receive_id=rid,
            receive_id_type=rtype,
            kind="handoff",
            title=title,
            body=body,
        )

    logs_dir = ROOT_DIR / "logs"
    backups_dir = ROOT_DIR / "backups"

    drift = check_cpolar_url_drift(
        log_path=logs_dir / "cpolar.out.log",
        state_file=settings.data_dir / ".last_cpolar_url",
        notify_fn=_send_feishu_alert,
    )
    health = check_local_services_health(
        cooldown_file=settings.data_dir / ".last_down_alert_ts",
        notify_fn=_send_feishu_alert,
    )
    backup = backup_sqlite_daily(settings.data_dir, backups_dir)
    rotated = rotate_logs_copytruncate(logs_dir)

    print(
        f"[watchdog {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"cpolar={drift['status']}({drift['current'] or 'none'}) "
        f"health={health} backup={backup['status']}({backup.get('files', 0)}) "
        f"rotated={rotated}",
        flush=True,
    )


if __name__ == "__main__":
    main()
