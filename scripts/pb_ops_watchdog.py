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
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timedelta
from io import BytesIO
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


def _detect_docker_env() -> tuple[str, dict[str, str]]:
    """探测宿主机 docker CLI 与 Lima Docker socket（兼容 launchd 精简 PATH 环境）"""
    env = os.environ.copy()
    home = Path.home()
    extra_paths = [
        str(home / ".local/bin"),
        str(home / ".local/docker-stack/lima/bin"),
        "/usr/local/bin",
        "/opt/homebrew/bin",
    ]
    env["PATH"] = ":".join(extra_paths + [env.get("PATH", "")])
    if not env.get("DOCKER_HOST"):
        lima_sock = home / ".lima/docker/sock/docker.sock"
        if lima_sock.exists():
            env["DOCKER_HOST"] = f"unix://{lima_sock}"
    docker_bin = shutil.which("docker", path=env["PATH"]) or ""
    return docker_bin, env


def _is_docker_container_running(container: str) -> tuple[bool, str, dict[str, str]]:
    docker_bin, env = _detect_docker_env()
    if not docker_bin or not container:
        return False, "", env
    try:
        r = subprocess.run(
            [docker_bin, "inspect", "-f", "{{.State.Running}}", container],
            capture_output=True,
            text=True,
            timeout=5,
            env=env,
        )
        return r.returncode == 0 and r.stdout.strip() == "true", docker_bin, env
    except Exception:
        return False, docker_bin, env


def _snapshot_from_docker_container(container: str, docker_bin: str, env: dict[str, str], dst_dir: Path) -> int:
    """在运行中的容器内对 /app/data 做 SQLite 在线一致性快照并流式解包到宿主机目录"""
    inner_script = (
        "import io, pathlib, shutil, sqlite3, sys, tarfile, tempfile\n"
        "src = pathlib.Path('/app/data')\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    tdir = pathlib.Path(td)\n"
        "    for db in sorted(src.glob('*.db')):\n"
        "        sc = sqlite3.connect(str(db), timeout=10)\n"
        "        dc = sqlite3.connect(str(tdir / db.name))\n"
        "        try:\n"
        "            with dc: sc.backup(dc)\n"
        "        finally:\n"
        "            dc.close(); sc.close()\n"
        "    for jf in sorted(src.glob('*.json')):\n"
        "        shutil.copy2(jf, tdir / jf.name)\n"
        "    buf = io.BytesIO()\n"
        "    with tarfile.open(fileobj=buf, mode='w') as tf:\n"
        "        for f in sorted(tdir.iterdir()):\n"
        "            tf.add(f, arcname=f.name)\n"
        "    sys.stdout.buffer.write(buf.getvalue())\n"
    )
    proc = subprocess.run(
        [docker_bin, "exec", container, "python3", "-c", inner_script],
        capture_output=True,
        timeout=30,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"docker backup failed: {proc.stderr.decode('utf-8', errors='ignore')[:300]}")
    backed = 0
    with tarfile.open(fileobj=BytesIO(proc.stdout), mode="r:") as tf:
        for member in tf.getmembers():
            if member.isfile() and "/" not in member.name and not member.name.startswith("."):
                src_f = tf.extractfile(member)
                if src_f is not None:
                    (dst_dir / member.name).write_bytes(src_f.read())
                    backed += 1
    return backed


def backup_sqlite_daily(
    data_dir: Path,
    backups_root: Path,
    *,
    keep_days: int = BACKUP_KEEP_DAYS,
    docker_container: str = "",
) -> dict[str, Any]:
    today = datetime.now().strftime("%Y-%m-%d")
    day_dir = backups_root / today
    if day_dir.exists() and any(day_dir.glob("*.db")):
        marker = day_dir / ".backup_source"
        if marker.exists():
            existing_source = marker.read_text(encoding="utf-8").strip() or "host"
        else:
            in_docker, _, _ = _is_docker_container_running(docker_container)
            existing_source = f"docker:{docker_container}" if in_docker else "host"
        return {"status": "already_backed_up", "source": existing_source, "dir": str(day_dir), "files": 0}

    tmp_dir = backups_root / f".tmp_{today}_{int(time.time())}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    backed = 0
    source = "host"
    try:
        in_docker, docker_bin, docker_env = _is_docker_container_running(docker_container)
        if in_docker:
            backed = _snapshot_from_docker_container(docker_container, docker_bin, docker_env, tmp_dir)
            source = f"docker:{docker_container}"
        else:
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

        (tmp_dir / ".backup_source").write_text(source + "\n", encoding="utf-8")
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

    return {"status": "backed_up", "source": source, "dir": str(day_dir), "files": backed, "pruned": pruned}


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
    docker_containers: tuple[str, ...] = (),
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
    for cname in docker_containers:
        running, _, _ = _is_docker_container_running(cname)
        results[f"docker:{cname}"] = bool(running)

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
        docker_containers=("cloudflared",),
        cooldown_file=settings.data_dir / ".last_down_alert_ts",
        notify_fn=_send_feishu_alert,
    )
    backup = backup_sqlite_daily(settings.data_dir, backups_dir, docker_container="ecom-agent")
    rotated = rotate_logs_copytruncate(logs_dir)

    print(
        f"[watchdog {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"cpolar={drift['status']}({drift['current'] or 'none'}) "
        f"health={health} backup={backup['status']}[{backup.get('source', 'host')}]({backup.get('files', 0)}) "
        f"rotated={rotated}",
        flush=True,
    )


if __name__ == "__main__":
    main()
