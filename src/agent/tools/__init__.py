from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.agent.margin_guard import MarginGuardrail
from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.staff_memory import StaffRagMemoryStore
from src.agent.tools.aftersale import register_aftersale_tools
from src.agent.tools.bi_ops import register_bi_ops_tools
from src.agent.tools.handoff import register_handoff_tools
from src.agent.tools.inventory import register_inventory_tools
from src.agent.tools.merchant_ops import register_merchant_ops_tools
from src.agent.tools.orders import register_order_tools
from src.agent.tools.policy import register_policy_tools
from src.agent.tools.presales import register_presales_tools
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.agent.tools.staff_workspace import StaffActionHooks, register_staff_workspace_tools
from src.channels.base import ChannelAdapter
from src.rag import LocalKnowledgeRAG

if TYPE_CHECKING:
    from src.storage import Storage


def build_default_tool_registry(
    adapter: ChannelAdapter,
    rag: LocalKnowledgeRAG | None,
    *,
    auto_refund_limit: float = 100.0,
    storage: Storage | None = None,
    default_min_margin_pct: float = 15.0,
    ops_scheduler: Any = None,
    staff_memory: StaffRagMemoryStore | None = None,
    staff_hooks: StaffActionHooks | None = None,
) -> ToolRegistry:
    """构建默认电商工具注册表（涵盖现有活跃工具与商家全链路运营/BI 工具）"""
    registry = ToolRegistry()
    margin_guard = MarginGuardrail(storage, default_min_margin_pct=default_min_margin_pct) if storage is not None else None
    register_presales_tools(registry, adapter)
    register_order_tools(registry, adapter)
    register_aftersale_tools(registry, adapter, auto_refund_limit=auto_refund_limit)
    register_inventory_tools(registry, adapter, rag=rag, margin_guard=margin_guard, storage=storage)
    register_merchant_ops_tools(
        registry,
        adapter,
        storage=storage,
        margin_guard=margin_guard,
        ops_scheduler=ops_scheduler,
    )
    register_bi_ops_tools(registry, adapter, storage=storage)
    register_staff_workspace_tools(
        registry,
        storage=storage,
        rag=rag,
        staff_memory=staff_memory,
        hooks=staff_hooks,
    )
    register_policy_tools(registry, rag)
    register_handoff_tools(registry)
    return registry


__all__ = ["ToolRegistry", "ToolSpec", "StaffActionHooks", "build_default_tool_registry"]
