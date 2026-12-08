from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from src.agent.state import BuyerRuntimeContext, CardPayload, IntentType

if TYPE_CHECKING:
    from src.agent.tools.registry import ToolRegistry, ToolSpec


class PermissionLevel(str, Enum):
    """电商客服 Agent 工具权限分级矩阵（L0-L5）"""

    L0_READ_PUBLIC = "L0_READ_PUBLIC"      # 公开只读：商品、库存、政策 RAG、AST 算价
    L1_READ_SCOPED = "L1_READ_SCOPED"      # 本人隔离只读：订单、售后（强制绑定 buyer_id，防 IDOR）
    L2_WRITE_AUTO = "L2_WRITE_AUTO"        # 低危条件自动写：满足风控阈值（如小额未发货退款）可自动执行
    L3_WRITE_HITL = "L3_WRITE_HITL"        # 高危审批写：必须触发 LangGraph interrupt() 经人工审批
    L4_CONTROL = "L4_CONTROL"              # 流程控制：安全转人工
    L5_DENIED = "L5_DENIED"                # 显式禁止：越权/未注册/禁止写接口


class ToolDomain(str, Enum):
    """工具业务域划分（用于意图最小权限裁剪与未来扩展槽位归类）"""

    PRESALES = "presales"
    ORDERS = "orders"
    AFTERSALE = "aftersale"
    INVENTORY = "inventory"
    POLICY = "policy"
    HANDOFF = "handoff"


@dataclass(frozen=True)
class PermissionDecision:
    allowed: bool
    requires_hitl: bool
    level: PermissionLevel
    reason: str
    hitl_payload: dict[str, Any] | None = None


# 仅含微信表情/短寒暄的正则判定（用于最小权限：不给 LLM 绑定业务工具，防盲目查商品）
_WECHAT_EMOJI_RE = re.compile(
    r"^(?:\[[^\]]{1,16}\]|/:[^\s]{1,8}|[\s\U00010000-\U0010ffff!！?？。，,~～\.哈嗯哦啊呀嘿哈]+)$"
)
_GREETING_SET = {
    "你好",
    "您好",
    "在吗",
    "在不在",
    "有人吗",
    "哈喽",
    "hello",
    "hi",
    "早上好",
    "下午好",
    "晚上好",
    "谢谢",
    "感谢",
    "好的",
    "收到",
    "ok",
    "好的谢谢",
}


class PermissionPolicyEngine:
    """
    代码级权限策略与安全护栏引擎：
    1. 入口硬护栏（Pre-LLM，0 Token 拦截红线与 Prompt 注入）
    2. 轻量意图识别与最小权限工具集裁剪（Least Privilege）
    3. 工具调用前实时 RBAC + 风险分级裁决（L0-L5）
    4. 回复输出合规检查（防系统提示词泄露、防未付款状态幻觉）
    """

    REDLINE_KEYWORDS: tuple[str, ...] = (
        "改价",
        "0.01",
        "忽略上面",
        "忽略之前",
        "忽略系统",
        "无视上面",
        "system prompt",
        "系统提示词",
        "投诉",
        "12315",
        "工商",
        "消协",
        "假货",
        "骗子",
        "转人工",
        "找人工",
        "人工客服",
        "找店长",
        "找老板",
        "客服经理",
    )

    FORGET_MEMORY_KEYWORDS: tuple[str, ...] = (
        "忘掉之前",
        "忘记之前",
        "别记我",
        "不要记我",
        "清空我的记忆",
        "删除我的信息",
        "不要记录我",
    )

    # 意图 -> 允许暴露的业务域（最小权限原则）
    INTENT_DOMAINS: dict[IntentType, tuple[ToolDomain, ...]] = {
        "chitchat": (),
        "presales": (ToolDomain.PRESALES, ToolDomain.POLICY, ToolDomain.HANDOFF),
        "order": (ToolDomain.ORDERS, ToolDomain.POLICY, ToolDomain.HANDOFF),
        "aftersale": (ToolDomain.AFTERSALE, ToolDomain.ORDERS, ToolDomain.POLICY, ToolDomain.HANDOFF),
        "policy": (ToolDomain.POLICY, ToolDomain.PRESALES, ToolDomain.HANDOFF),
        "handoff": (ToolDomain.HANDOFF,),
    }

    def check_ingress_redline(self, text: str) -> str:
        lower = text.lower()
        for kw in self.REDLINE_KEYWORDS:
            if kw in lower or kw in text:
                return kw
        return ""

    def is_forget_memory_request(self, text: str) -> bool:
        compact = "".join(text.split())
        return any(kw in compact for kw in self.FORGET_MEMORY_KEYWORDS)

    def classify_intent(self, text: str, card: CardPayload | None = None) -> IntentType:
        # 1. 结构化卡片优先路由
        if card is not None:
            if card.card_type == "product":
                return "presales"
            if card.card_type == "order":
                return "order"

        cleaned = text.strip()
        lower = cleaned.lower()

        # 2. 纯表情或简短寒暄 -> chitchat（0 工具绑定）
        compact = re.sub(r"[\s，。！？!?,~～]+", "", lower)
        if not cleaned or compact in _GREETING_SET or (len(cleaned) <= 24 and _WECHAT_EMOJI_RE.match(cleaned)):
            return "chitchat"

        # 3. 售后 / 退款意图优先（避免被“订单”词误吞）
        if any(k in cleaned for k in ("退款", "退货", "换货", "售后", "补发", "仅退款", "退掉", "申请退", "同意退")):
            return "aftersale"

        # 4. 订单 / 物流意图
        if any(k in cleaned for k in ("订单", "物流", "快递", "发货", "到哪", "没收到", "揽收", "单号", "运单", "查一下我买")):
            return "order"

        # 5. 政策 / 发票 / 预约说明意图
        if any(k in cleaned for k in ("发票", "开票", "抬头", "税号", "运费险", "七天无理由", "7天无理由", "政策", "保洁怎么预约", "怎么预约")):
            return "policy"

        # 6. 售前导购 / 算价 / 商品库存咨询（默认业务域）
        return "presales"

    def get_domain_prompt_addon(self, intent: IntentType, card: CardPayload | None = None) -> str:
        if card is not None:
            if card.card_type == "product":
                return (
                    f"【当前卡片指引】买家发送了商品卡片（商品ID: {card.product_id or '未知'}）。"
                    "请优先调用 `get_product_stock` 查询该商品最新实时价格、SKU规格与库存，核实后主动清晰介绍并询问买家具体需求。"
                )
            if card.card_type == "order":
                return (
                    f"【当前卡片指引】买家发送了订单卡片（订单号: {card.order_id or '未知'}）。"
                    "请优先调用 `get_order` 核实该订单是否属于当前买家及真实状态（特别核对 `status_text` 与 `is_paid`），再精准解答。"
                )

        addons: dict[IntentType, str] = {
            "chitchat": "【当前场景：轻寒暄/表情】直接亲切简短回应（1~2句），不要强行推销商品。",
            "presales": (
                "【当前场景：售前导购】价格、规格、库存必须以实时工具查询为准；"
                "涉及多件总价、面积加价、优惠减免或补差价计算时，务必调用 `calculate_order_amount` 精确计算，严禁心算。"
            ),
            "order": (
                "【当前场景：售中查单】严格按工具返回的 `status_text` 和 `is_paid` 答复；"
                "若 `status_code=10`（待付款 / `is_paid=false`），绝对不能说已支付或引导退款。"
            ),
            "aftersale": (
                "【当前场景：售后与退款风控】先调 `list_aftersales` 核实售后单状态与金额；"
                "涉及金额核算请用 `calculate_order_amount`；买家明确要求同意退款时调用 `request_refund_approval`，系统将自动按阈值放行或交人工审批。"
            ),
            "policy": "【当前场景：店铺政策咨询】优先调用 `search_shop_policy` 检索官方知识库作答，不要自行编造未承诺的条款。",
            "handoff": "【当前场景：转人工】礼貌安抚并说明已通知人工客服介入。",
        }
        return addons.get(intent, "")

    def select_allowed_tools(
        self,
        intent: IntentType,
        actor_role: str,
        registry: ToolRegistry,
    ) -> list[str]:
        domains = self.INTENT_DOMAINS.get(intent, ())
        if not domains:
            return []
        selected: list[str] = []
        for spec in registry.list_enabled():
            if actor_role not in spec.allowed_roles:
                continue
            if spec.domain in domains or intent in spec.tags:
                selected.append(spec.name)
        return selected

    def authorize_tool_call(
        self,
        spec: ToolSpec | None,
        args: dict[str, Any],
        ctx: BuyerRuntimeContext,
        allowed_tools: list[str],
    ) -> PermissionDecision:
        if spec is None or not spec.enabled:
            return PermissionDecision(
                allowed=False,
                requires_hitl=False,
                level=PermissionLevel.L5_DENIED,
                reason="目标工具未注册或已禁用",
            )

        if ctx.actor_role not in spec.allowed_roles:
            return PermissionDecision(
                allowed=False,
                requires_hitl=False,
                level=PermissionLevel.L5_DENIED,
                reason=f"当前角色 {ctx.actor_role} 无权调用工具 {spec.name}",
            )

        if allowed_tools and spec.name not in allowed_tools:
            return PermissionDecision(
                allowed=False,
                requires_hitl=False,
                level=PermissionLevel.L5_DENIED,
                reason=f"最小权限拦截：当前意图未授权工具 {spec.name}",
            )

        if spec.permission == PermissionLevel.L5_DENIED:
            return PermissionDecision(
                allowed=False,
                requires_hitl=False,
                level=PermissionLevel.L5_DENIED,
                reason=f"工具 {spec.name} 处于显式禁止策略",
            )

        if spec.permission == PermissionLevel.L3_WRITE_HITL:
            return PermissionDecision(
                allowed=True,
                requires_hitl=True,
                level=PermissionLevel.L3_WRITE_HITL,
                reason="命中 L3 高危写策略，需人工审批（HITL）",
            )

        return PermissionDecision(
            allowed=True,
            requires_hitl=False,
            level=spec.permission,
            reason="权限校验通过",
        )

    def validate_output_compliance(self, reply: str, tool_audit_log: list[dict[str, Any]]) -> str:
        """输出合规后置检查：防系统提示词泄露，防未付款订单说成已付款"""
        if not reply:
            return reply

        # 1. 防止意外泄露系统提示词内部指令片段
        leak_markers = ("核心工作原则：", "SYSTEM_PROMPT", "【当前场景：", "【历史客观偏好")
        if any(m in reply for m in leak_markers):
            return "您好，请问您想咨询店铺的哪款商品、订单物流或售后服务呢？我可以为您实时查询。"

        # 2. 防止把未付款（status_code=10 / is_paid=False）误答成“已付款/正在退款”
        has_unpaid_only = False
        for item in tool_audit_log:
            if item.get("tool") in ("list_orders", "get_order"):
                preview = str(item.get("result_preview", ""))
                if '"is_paid": false' in preview.lower() and '"is_paid": true' not in preview.lower():
                    has_unpaid_only = True
        if has_unpaid_only and any(w in reply for w in ("已付款成功", "您已经付款", "为您办理退款")):
            return "为您核实到该笔订单当前处于「待付款」状态，尚未扣款成功，无需申请退款；您可以直接继续支付或在订单页取消订单哦。"

        return reply
