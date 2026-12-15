from __future__ import annotations

import ast
import asyncio
import json
import operator
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from src.agent.permissions import PermissionLevel
from src.agent.state import BuyerRuntimeContext

# ---------------- Layer B: Safe AST Math Sandbox ----------------

_ALLOWED_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_ALLOWED_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, Callable[..., float]] = {
    "round": round,
    "min": min,
    "max": max,
    "abs": abs,
}


class SafeMathSandboxError(ValueError):
    """算术沙箱拒绝非法或危险表达式"""


class SafeMathSandbox:
    """
    纯 Python AST 白名单算术核算沙箱（严禁 eval/exec/import/属性访问/幂运算 DoS）。
    专为电商客服精确计算多件总价、面积加价、满减优惠、部分退款金额设计。
    """

    MAX_EXPR_LEN = 120
    MAX_AST_NODES = 30
    MAX_ABS_VALUE = 1e7

    @classmethod
    def evaluate(cls, expression: str) -> float:
        expr = (expression or "").strip()
        if not expr:
            raise SafeMathSandboxError("表达式不能为空")
        if len(expr) > cls.MAX_EXPR_LEN:
            raise SafeMathSandboxError(f"表达式长度超过上限 ({cls.MAX_EXPR_LEN})")
        if "**" in expr or "__" in expr:
            raise SafeMathSandboxError("禁止幂运算或双下划线表达式")

        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise SafeMathSandboxError(f"非法算术语法: {exc.msg}") from exc

        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > cls.MAX_AST_NODES:
            raise SafeMathSandboxError(f"表达式复杂度超过上限 ({cls.MAX_AST_NODES} 节点)")

        val = cls._eval_node(tree.body)
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise SafeMathSandboxError("计算结果必须是数值")
        if abs(val) > cls.MAX_ABS_VALUE:
            raise SafeMathSandboxError("计算结果超出安全金额范围")
        return round(float(val), 2)

    @classmethod
    def _eval_node(cls, node: ast.AST) -> float:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                if abs(node.value) > cls.MAX_ABS_VALUE:
                    raise SafeMathSandboxError("常量数值超出安全范围")
                return float(node.value)
            raise SafeMathSandboxError("仅允许整数或浮点数常量")

        if isinstance(node, ast.UnaryOp):
            fn = _ALLOWED_UNARY_OPS.get(type(node.op))
            if fn is None:
                raise SafeMathSandboxError(f"不支持的一元运算: {type(node.op).__name__}")
            return fn(cls._eval_node(node.operand))

        if isinstance(node, ast.BinOp):
            fn = _ALLOWED_BIN_OPS.get(type(node.op))
            if fn is None:
                raise SafeMathSandboxError(f"不支持的二元运算: {type(node.op).__name__}")
            left = cls._eval_node(node.left)
            right = cls._eval_node(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise SafeMathSandboxError("除数不能为 0")
            res = fn(left, right)
            if abs(res) > cls.MAX_ABS_VALUE:
                raise SafeMathSandboxError("中间结果超出安全范围")
            return res

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
                raise SafeMathSandboxError("仅允许调用白名单数学函数: round, min, max, abs")
            if node.keywords:
                raise SafeMathSandboxError("白名单函数不支持关键字参数")
            if len(node.args) > 5:
                raise SafeMathSandboxError("函数参数过多")
            args = [cls._eval_node(a) for a in node.args]
            fname = node.func.id
            if fname == "abs":
                if len(args) != 1:
                    raise SafeMathSandboxError("abs 仅接受 1 个数值参数")
                return float(abs(args[0]))
            if fname == "round":
                if len(args) not in (1, 2):
                    raise SafeMathSandboxError("round 仅接受 1 或 2 个参数")
                if len(args) == 2:
                    ndigits = int(args[1])
                    if ndigits < -4 or ndigits > 6:
                        raise SafeMathSandboxError("round 小数位数必须在 -4 到 6 之间")
                    return float(round(args[0], ndigits))
                return float(round(args[0]))
            if fname in ("min", "max"):
                if len(args) < 2:
                    raise SafeMathSandboxError(f"{fname} 至少需要 2 个数值参数")
                return float(_ALLOWED_FUNCS[fname](*args))
            raise SafeMathSandboxError(f"不支持的函数调用: {fname}")

        raise SafeMathSandboxError(f"安全沙箱禁止节点类型: {type(node).__name__}")


# ---------------- Layer A: PII Redaction & Tool Execution Sandbox ----------------

_PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d)[\s\-]?\d{4}[\s\-]?(\d{4})(?!\d)")
_IDCARD_RE = re.compile(r"(?<!\d)([1-9]\d{5})(?:19|20)\d{6}(\d{3}[\dXx])(?!\d)")
_BANKCARD_RE = re.compile(r"(?<!\d)(\d{4})(?:[\s\-]?\d{4}){2,3}[\s\-]?(\d{3,4})(?!\d)")
_TOKEN_RE = re.compile(r"(?i)(bearer\s+|access_token[\"'\s:=]+)([A-Za-z0-9_\-\.]{12,})")
_DETAIL_ADDR_RE = re.compile(
    r"[\u4e00-\u9fff]{2,10}(?:区|县|路|街|道|花园|小区|广场|大厦|公寓|现代城)"
    r"(?:[\u4e00-\u9fffA-Za-z0-9\-]{0,12}(?:\d+号楼|\d+栋|\d+幢|\d+单元|\d+号|\d+室|\d+楼|[A-Za-z]座\d{0,5}))+"
)
_DOORPLATE_RE = re.compile(
    r"(?:\d+号楼|\d+栋|\d+幢|[A-Za-z]座)\s*(?:\d+单元\s*)?\d{2,5}室?"
)


def redact_pii_text(text: str) -> tuple[str, int]:
    """对送入 LLM 上下文、调试快照和公开日志的文本执行 PII 与凭证脱敏（含分隔符手机号/银行卡与精确门牌地址）"""
    count = 0

    def _sub(pattern: re.Pattern[str], repl: str, src: str) -> str:
        nonlocal count
        new_src, n = pattern.subn(repl, src)
        count += n
        return new_src

    out = _sub(_PHONE_RE, r"\1****\2", text)
    out = _sub(_IDCARD_RE, r"\1********\2", out)
    out = _sub(_BANKCARD_RE, r"\1********\2", out)
    out = _sub(_TOKEN_RE, r"\1[REDACTED]", out)
    out = _sub(_DETAIL_ADDR_RE, "[详细地址已脱敏]", out)
    out = _sub(_DOORPLATE_RE, "[门牌号已脱敏]", out)
    return out, count


def redact_pii_obj(value: Any) -> tuple[Any, int]:
    if isinstance(value, str):
        return redact_pii_text(value)
    if isinstance(value, list):
        total = 0
        out_list = []
        for item in value:
            v, c = redact_pii_obj(item)
            total += c
            out_list.append(v)
        return out_list, total
    if isinstance(value, dict):
        total = 0
        out_dict = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if key_lower in ("access_token", "app_secret", "api_key", "authorization", "password"):
                out_dict[k] = "[REDACTED]"
                total += 1
            else:
                rv, c = redact_pii_obj(v)
                total += c
                out_dict[k] = rv
        return out_dict, total
    return value, 0


@dataclass
class SandboxExecutionResult:
    ok: bool
    status: str  # ok | timeout | denied | duplicate_loop | idempotent_blocked | error
    data: Any
    llm_content: str
    audit: dict[str, Any] = field(default_factory=dict)


class ToolSandbox:
    """
    统一工具执行沙箱：
    1. 参数长度与非法控制字符清洗
    2. 单次超时隔离 (asyncio.wait_for)
    3. 单轮调用配额与重复调用死循环拦截
    4. 写操作短时幂等锁 (防重试/连点重复退款)
    5. 输出截断 (<=3000 字) + PII/凭证自动脱敏 + 异常堆栈隐藏
    6. 结构化审计留痕
    """

    MAX_ARG_STR_LEN = 500
    MAX_OUTPUT_CHARS = 3000
    IDEMPOTENCY_TTL_SECONDS = 60.0

    def __init__(
        self,
        default_timeout_s: float = 10.0,
        max_calls_per_turn: int = 8,
        staff_max_calls_per_turn: int = 20,
    ) -> None:
        self.default_timeout_s = default_timeout_s
        self.max_calls_per_turn = max_calls_per_turn
        self.staff_max_calls_per_turn = staff_max_calls_per_turn
        self._idempotency_cache: dict[str, float] = {}

    def sanitize_args(
        self,
        args: dict[str, Any],
        *,
        max_arg_str_len: int | None = None,
    ) -> dict[str, Any]:
        limit = max_arg_str_len if (max_arg_str_len and max_arg_str_len > 0) else self.MAX_ARG_STR_LEN
        cleaned: dict[str, Any] = {}
        for k, v in (args or {}).items():
            if isinstance(v, str):
                # 剔除 NUL 等不可见控制字符并限制单参数最大长度
                v_clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v).strip()
                cleaned[k] = v_clean[:limit]
            else:
                cleaned[k] = v
        return cleaned

    def _prune_idempotency(self) -> None:
        now = time.time()
        expired = [k for k, ts in self._idempotency_cache.items() if now - ts > self.IDEMPOTENCY_TTL_SECONDS]
        for k in expired:
            del self._idempotency_cache[k]

    def acquire_idempotency_key(self, key: str) -> bool:
        """若 60 秒内已执行过相同写操作返回 False，否则加锁返回 True"""
        self._prune_idempotency()
        if key in self._idempotency_cache:
            return False
        self._idempotency_cache[key] = time.time()
        return True

    async def execute(
        self,
        *,
        tool_name: str,
        domain: str,
        permission_level: PermissionLevel,
        fn: Callable[[dict[str, Any], BuyerRuntimeContext], Awaitable[Any]],
        args: dict[str, Any],
        ctx: BuyerRuntimeContext,
        calls_so_far: int = 0,
        seen_signatures: list[str] | None = None,
        timeout_s: float | None = None,
        idempotent_target_id: str = "",
        max_arg_str_len: int | None = None,
    ) -> SandboxExecutionResult:
        t0 = time.perf_counter()
        safe_args = self.sanitize_args(args, max_arg_str_len=max_arg_str_len)
        sig = f"{tool_name}:{json.dumps(safe_args, ensure_ascii=False, sort_keys=True)}"

        # 1. 单轮工具总次数配额熔断（按角色区分：管理员运营允许更多工具，买家严格限 8 次）
        is_staff = ctx.actor_role in ("staff", "admin")
        effective_limit = self.staff_max_calls_per_turn if is_staff else self.max_calls_per_turn
        reply_target_role = "管理员" if is_staff else "买家"
        if calls_so_far >= effective_limit:
            err = {"error": f"本轮工具调用次数已达安全上限({effective_limit})，请直接基于已有信息答复{reply_target_role}。"}
            return self._wrap_result(
                ok=False,
                status="quota_exceeded",
                tool_name=tool_name,
                domain=domain,
                permission_level=permission_level,
                safe_args=safe_args,
                data=err,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                blocked_reason="超过单轮工具调用上限",
            )

        # 2. 相同参数死循环检测（只读工具连续重复调用拦截）
        if seen_signatures is not None and sig in seen_signatures:
            err = {"error": "刚才已使用相同参数查询过该工具，请勿重复调用，直接根据前一次结果回答。"}
            return self._wrap_result(
                ok=False,
                status="duplicate_loop",
                tool_name=tool_name,
                domain=domain,
                permission_level=permission_level,
                safe_args=safe_args,
                data=err,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                blocked_reason="检测到重复参数工具调用死循环",
            )

        # 3. 写操作短时幂等锁
        if idempotent_target_id:
            idem_key = f"{ctx.buyer_id}:{tool_name}:{idempotent_target_id}"
            if not self.acquire_idempotency_key(idem_key):
                err = {"status": "duplicate_write_blocked", "message": "该笔写操作刚刚已提交处理，已触发幂等保护避免重复执行。"}
                return self._wrap_result(
                    ok=False,
                    status="idempotent_blocked",
                    tool_name=tool_name,
                    domain=domain,
                    permission_level=permission_level,
                    safe_args=safe_args,
                    data=err,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    blocked_reason="命中写操作幂等保护锁",
                )

        # 4. 超时隔离执行
        effective_timeout = timeout_s or self.default_timeout_s
        try:
            raw_res = await asyncio.wait_for(fn(safe_args, ctx), timeout=effective_timeout)
            return self._wrap_result(
                ok=True,
                status="ok",
                tool_name=tool_name,
                domain=domain,
                permission_level=permission_level,
                safe_args=safe_args,
                data=raw_res,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
            )
        except asyncio.TimeoutError:
            err = {"error": f"工具 {tool_name} 执行超时（>{effective_timeout:.0f}s），请向买家致歉并稍后重试或转人工。"}
            return self._wrap_result(
                ok=False,
                status="timeout",
                tool_name=tool_name,
                domain=domain,
                permission_level=permission_level,
                safe_args=safe_args,
                data=err,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                blocked_reason=f"工具执行超过 {effective_timeout}s 超时阈值",
            )
        except Exception as exc:
            # 隐藏完整内部堆栈，仅保留安全错误摘要
            safe_err_msg, _ = redact_pii_text(str(exc)[:180])
            err = {"error": f"工具执行失败：{safe_err_msg}"}
            return self._wrap_result(
                ok=False,
                status="error",
                tool_name=tool_name,
                domain=domain,
                permission_level=permission_level,
                safe_args=safe_args,
                data=err,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                blocked_reason=safe_err_msg,
            )

    def _wrap_result(
        self,
        *,
        ok: bool,
        status: str,
        tool_name: str,
        domain: str,
        permission_level: PermissionLevel,
        safe_args: dict[str, Any],
        data: Any,
        elapsed_ms: float,
        blocked_reason: str = "",
    ) -> SandboxExecutionResult:
        redacted_data, redacted_count = redact_pii_obj(data)
        serialized = json.dumps(redacted_data, ensure_ascii=False)
        truncated = len(serialized) > self.MAX_OUTPUT_CHARS
        llm_content = serialized[: self.MAX_OUTPUT_CHARS]
        if truncated:
            llm_content += "...(已按安全上限截断)"

        audit = {
            "tool": tool_name,
            "domain": domain,
            "permission": permission_level.value,
            "args": safe_args,
            "status": status,
            "duration_ms": round(elapsed_ms, 2),
            "redacted_count": redacted_count,
            "truncated": truncated,
            "blocked_reason": blocked_reason,
            "result_preview": llm_content[:400],
        }
        return SandboxExecutionResult(
            ok=ok,
            status=status,
            data=redacted_data,
            llm_content=llm_content,
            audit=audit,
        )
