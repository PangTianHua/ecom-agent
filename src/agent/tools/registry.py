from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from pydantic import BaseModel

from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.state import BuyerRuntimeContext

ToolHandler = Callable[[dict[str, Any], BuyerRuntimeContext], Awaitable[Any]]


@dataclass
class ToolSpec:
    """
    声明式业务工具元数据。
    未来新增任意库存管理、订单修改、自动退款或售后工具时，只需注册一个 ToolSpec，
    即可自动融入统一 LangGraph 状态图的路由、权限校验、双层沙箱与 HITL 审批闭环。
    """

    name: str
    description: str
    domain: ToolDomain
    permission: PermissionLevel
    args_schema: type[BaseModel]
    handler: ToolHandler
    allowed_roles: tuple[str, ...] = ("buyer", "staff", "admin")
    timeout_s: float = 10.0
    idempotent: bool = False
    enabled: bool = True
    extension_slot: bool = False  # True 表示预留扩展位（如库存管理/改地址），默认不向买家暴露或等待平台接口开通
    max_arg_str_len: int | None = None  # 可选：覆盖 ToolSandbox.MAX_ARG_STR_LEN（仅限商家长参数发品/改品工具）
    tags: tuple[str, ...] = field(default_factory=tuple)

    def to_openai_schema(self) -> dict[str, Any]:
        """导出为标准 OpenAI / LangChain bind_tools 工具 Schema（不包含任何 buyer_id 字段防越权）"""
        json_schema = self.args_schema.model_json_schema()
        json_schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": json_schema,
            },
        }


class ToolRegistry:
    """统一工具插件注册中心：按名称/域/角色管理全部业务工具与未来扩展位"""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def list_all(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def list_enabled(self) -> list[ToolSpec]:
        return [s for s in self._specs.values() if s.enabled]

    def list_names_for_role(self, role: str) -> list[str]:
        return [s.name for s in self._specs.values() if s.enabled and role in s.allowed_roles]

    def export_openai_tools(self, names: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for n in names:
            spec = self._specs.get(n)
            if spec and spec.enabled:
                out.append(spec.to_openai_schema())
        return out

    def describe_extensions(self) -> list[dict[str, Any]]:
        """返回所有已注册工具及预留扩展位清单（供文档、健康检查与运维查看）"""
        return [
            {
                "name": s.name,
                "domain": s.domain.value,
                "permission": s.permission.value,
                "allowed_roles": list(s.allowed_roles),
                "enabled": s.enabled,
                "extension_slot": s.extension_slot,
                "description": s.description,
            }
            for s in self._specs.values()
        ]
