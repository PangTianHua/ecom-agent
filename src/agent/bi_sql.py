from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from src.agent.sandbox import redact_pii_obj


class BiSqlSandboxError(ValueError):
    """只读 BI SQL 安全校验拒绝"""


class ReadOnlyBiSqlSandbox:
    """
    面向商家 BI 问答的只读 SQL 安全沙箱：
    1. 严格白名单表（sessions / messages / approvals / events / daily_usage / service_bookings / sku_costs），
       物理屏蔽系统配置表（kv_settings / feishu_msg_links）与 DDL/DML 语句；
    2. 禁止多语句、注释绕过与越界 LIMIT（无 LIMIT 自动补 LIMIT 50，上限 100）；
    3. 以 SQLite URI `?mode=ro` 只读模式打开连接，结果自动经 PII 脱敏。
    """

    ALLOWED_TABLES: frozenset[str] = frozenset(
        {"sessions", "messages", "approvals", "events", "daily_usage", "service_bookings", "sku_costs"}
    )
    FORBIDDEN_KEYWORDS = re.compile(
        r"\b(insert|update|delete|drop|alter|create|replace|pragma|attach|detach|vacuum|reindex|trigger|begin|commit|rollback|kv_settings|feishu_msg_links|sqlite_master|sqlite_schema)\b",
        re.I,
    )
    _LIMIT_RE = re.compile(r"\blimit\s+(\d+)\b", re.I)

    @classmethod
    def validate_and_rewrite(cls, sql: str) -> str:
        cleaned = (sql or "").strip()
        if not cleaned:
            raise BiSqlSandboxError("SQL 不能为空")
        if len(cleaned) > 1000:
            raise BiSqlSandboxError("SQL 长度超出 1000 字符上限")
        if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
            raise BiSqlSandboxError("只读 BI SQL 禁止包含注释符号")
        if cleaned.endswith(";"):
            cleaned = cleaned[:-1].strip()
        if ";" in cleaned:
            raise BiSqlSandboxError("禁止执行多条 SQL 语句")
        if not re.match(r"^(select|with)\b", cleaned, flags=re.I):
            raise BiSqlSandboxError("仅允许 SELECT 或 WITH 只读查询语句")
        if cls.FORBIDDEN_KEYWORDS.search(cleaned):
            raise BiSqlSandboxError("检测到禁止的写操作、系统表或 PRAGMA 关键字")

        # 若未显式指定 LIMIT，自动追加 LIMIT 50；若超过 100 则钳位至 100
        m_lim = cls._LIMIT_RE.search(cleaned)
        if m_lim:
            lim_val = int(m_lim.group(1))
            if lim_val > 100:
                cleaned = cls._LIMIT_RE.sub("LIMIT 100", cleaned, count=1)
        else:
            cleaned = f"{cleaned} LIMIT 50"
        return cleaned

    @classmethod
    def execute(cls, db_path: Path, sql: str) -> dict[str, Any]:
        safe_sql = cls.validate_and_rewrite(sql)
        if not db_path.exists():
            return {"ok": False, "errmsg": f"数据库文件不存在: {db_path}"}
        uri = f"file:{db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.execute(safe_sql)
            cols = [d[0] for d in (cur.description or [])]
            raw_rows = [dict(r) for r in cur.fetchall()]
        except sqlite3.Error as exc:
            raise BiSqlSandboxError(f"SQL 执行失败: {exc}") from exc
        finally:
            conn.close()

        safe_rows, _ = redact_pii_obj(raw_rows)
        return {
            "ok": True,
            "sql": safe_sql,
            "columns": cols,
            "row_count": len(safe_rows),
            "rows": safe_rows,
        }
