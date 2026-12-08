from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.rag import LocalKnowledgeRAG


class SearchPolicyArgs(BaseModel):
    query: str = Field(description="买家咨询的店铺政策、服务预约、退换货或发票问题关键词")


def register_policy_tools(registry: ToolRegistry, rag: LocalKnowledgeRAG | None) -> None:
    async def handle_search_policy(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        query = str(args.get("query") or "").strip()
        if rag:
            return await rag.asearch(query, top_k=3)
        return [{"title": "通用售后政策", "content": "本店支持 7 天无理由退换货，下单赠运费险；大额退款需人工审核。"}]

    registry.register(
        ToolSpec(
            name="search_shop_policy",
            description="检索店铺官方知识库（退换货政策、退款时效、运费险、发货物流、保洁预约说明、发票开具等）。",
            domain=ToolDomain.POLICY,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=SearchPolicyArgs,
            handler=handle_search_policy,
            tags=("policy", "rag", "read"),
        )
    )
