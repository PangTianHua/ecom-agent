from __future__ import annotations

from src.agent.tools.aftersale import register_aftersale_tools
from src.agent.tools.handoff import register_handoff_tools
from src.agent.tools.inventory import register_inventory_tools
from src.agent.tools.orders import register_order_tools
from src.agent.tools.policy import register_policy_tools
from src.agent.tools.presales import register_presales_tools
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.channels.base import ChannelAdapter
from src.rag import LocalKnowledgeRAG


def build_default_tool_registry(
    adapter: ChannelAdapter,
    rag: LocalKnowledgeRAG | None,
    *,
    auto_refund_limit: float = 100.0,
) -> ToolRegistry:
    """构建默认电商工具注册表（涵盖现有活跃工具与库存/改地址/补发等预留扩展位）"""
    registry = ToolRegistry()
    register_presales_tools(registry, adapter)
    register_order_tools(registry, adapter)
    register_aftersale_tools(registry, adapter, auto_refund_limit=auto_refund_limit)
    register_inventory_tools(registry, adapter, rag=rag)
    register_policy_tools(registry, rag)
    register_handoff_tools(registry)
    return registry


__all__ = ["ToolRegistry", "ToolSpec", "build_default_tool_registry"]
