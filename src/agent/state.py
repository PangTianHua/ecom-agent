from dataclasses import dataclass, field
from typing import Annotated, Any, Literal
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


IntentType = Literal["presales", "calc", "order", "aftersale", "policy", "chitchat", "handoff", "merchant_ops"]
ActorRole = Literal["buyer", "staff", "admin"]


@dataclass(frozen=True)
class CardPayload:
    """微信小店或工作台入站的结构化卡片/图片载荷"""

    card_type: Literal["product", "order", "image", "unknown"]
    product_id: str = ""
    order_id: str = ""
    title: str = ""
    media_id: str = ""
    pic_url: str = ""
    vision_summary: str = ""
    raw_preview: str = ""


@dataclass(frozen=True)
class BuyerRuntimeContext:
    """
    LangGraph v1.x context_schema 运行时不可伪造上下文。
    由服务端网关/编排层注入，绝不暴露给大模型作为可伪造的 Tool 参数。
    """

    buyer_id: str
    channel: str = "web_sim"
    actor_role: ActorRole = "buyer"
    session_remark: str = ""
    session_note: str = ""
    trace_id: str = ""
    incoming_card: CardPayload | None = None
    staged_images: tuple[str, ...] = ()


@dataclass
class AgentResult:
    """Agent 单轮执行（或中断恢复）返回给会话编排层的标准化结果"""

    reply: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    handoff_reason: str = ""
    approval_request: dict[str, Any] | None = None
    interrupt_id: str = ""
    thread_id: str = ""
    model: str = "rule_fallback"
    usage: dict[str, Any] = field(default_factory=dict)
    graph_trace: list[str] = field(default_factory=list)
    intent: str = ""
    memory_updates: list[dict[str, Any]] = field(default_factory=list)


class EcomGraphState(TypedDict, total=False):
    """LangGraph 统一状态图 Schema"""

    # 短期对话消息，由 LangGraph AsyncSqliteSaver 持久化，通过 add_messages 追加合并
    messages: Annotated[list[BaseMessage], add_messages]

    # 当前轮输入与路由信息（每轮入口重置，避免跨轮状态污染）
    user_input: str
    intent: IntentType
    allowed_tools: list[str]
    long_term_memories: list[dict[str, Any]]
    memory_cleared_by_buyer: bool
    image_analysis: str

    # 执行控制与安全审计
    tool_rounds: int
    tool_calls_count: int
    seen_tool_signatures: list[str]
    tool_audit_log: list[dict[str, Any]]
    graph_trace: list[str]
    pending_hitl_calls: list[dict[str, Any]]
    hitl_escalated: bool

    # 降级/输出/用量
    budget_exceeded: bool
    llm_failed_error: str
    final_reply: str
    handoff_reason: str
    model_used: str
    token_usage: dict[str, int]
    memory_updates: list[dict[str, Any]]
