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
            description=(
                "仅在以下严格情况调用将当前会话转接人工客服："
                "1) 买家明确提出要找人工/客服/店长；"
                "2) 买家情绪明显激动、产生投诉或售后纠纷；"
                "3) 系统接口报错导致完全无法推进。"
                "注意：遇到大面积定制询价、加急预约、多项目咨询等正常售前需求时，禁止擅自调用本工具转人工，应先收集需求并告知买家可回复「转人工」对接。"
            ),
            domain=ToolDomain.HANDOFF,
            permission=PermissionLevel.L4_CONTROL,
            args_schema=EscalateToHumanArgs,
            handler=handle_escalate,
            tags=("handoff", "control"),
        )
    )
