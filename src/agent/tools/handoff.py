from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec


class EscalateToHumanArgs(BaseModel):
    reason: str = Field(default="模型判定需人工介入", description="转人工原因简述")


def register_handoff_tools(registry: ToolRegistry) -> None:
    async def handle_escalate(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        reason = str(args.get("reason") or "模型判定需人工介入").strip()
        return {"_escalate_to_human": True, "status": "escalated", "reason": reason}

    registry.register(
        ToolSpec(
            name="escalate_to_human",
            description="当买家情绪激动、明确要求找人工、涉及投诉纠纷、定制报价或当前工具无法处理时，将当前会话转接给人工客服。",
            domain=ToolDomain.HANDOFF,
            permission=PermissionLevel.L4_CONTROL,
            args_schema=EscalateToHumanArgs,
            handler=handle_escalate,
            tags=("handoff", "control"),
        )
    )
