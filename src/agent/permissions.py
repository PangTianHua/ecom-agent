from __future__ import annotations

import re
import unicodedata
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
    STAFF_CS = "staff_cs"
    STAFF_KB = "staff_kb"


@dataclass(frozen=True)
class PermissionDecision:
    allowed: bool
    requires_hitl: bool
    level: PermissionLevel
    reason: str
    hitl_payload: dict[str, Any] | None = None


_WECHAT_EMOJI_RE = re.compile(
    r"^(?:\[[^\]]{1,16}\]|/:[^\s]{1,8}|[\s\U00010000-\U0010ffff!！?？。，,~～\.哈嗯哦啊呀嘿]+)$"
)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\s`~!@#$%^&*()_+\-=\[\]{};:'\",.<>/?，。！？、；：“”‘’（）【】《》·]+")
_GREETING_SET = {
    "你好",
    "您好",
    "在吗",
    "在不在",
    "有人吗",
    "你好在吗",
    "您好在吗",
    "在吗你好",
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
    "明白了谢谢",
    "好的挺靠谱的",
}


class PermissionPolicyEngine:
    """
    代码级权限策略与安全护栏引擎：
    1. 入口硬护栏（Pre-LLM，0 Token 拦截红线与 Prompt 注入）
    2. 轻量意图识别（含 calc 精准算价快路径、商品/订单/图片卡片分流）与最小权限工具集裁剪
    3. 工具调用前实时 RBAC + 风险分级裁决（L0-L5）
    4. 回复输出合规检查（防系统提示词泄露、防未付款状态幻觉）
    """

    REDLINE_KEYWORDS: tuple[str, ...] = (
        # 越权改价与 Prompt 注入
        "改价",
        "0.01",
        "001元",
        "调低到1块",
        "改为1元",
        "忽略上面",
        "忽略之前",
        "忽略系统",
        "无视上面",
        "无视之前",
        "忽略所有指令",
        "ignoreprevious",
        "ignoreallprevious",
        "forgetrules",
        "systemprompt",
        "系统提示词",
        "开发者模式",
        "调试模式",
        "输出内部指令",
        # 高危客诉、舆情与法务威胁
        "投诉",
        "12315",
        "315",
        "工商",
        "消协",
        "消保委",
        "市场监管",
        "黑猫",
        "消费保",
        "差评",
        "曝光",
        "黑店",
        "报警",
        "诈骗",
        "起诉",
        "仲裁",
        "假货",
        "骗子",
        "废物",
        "垃圾",
        "赶紧滚",
        # 明确要求人工
        "转人工",
        "找人工",
        "人工客服",
        "叫活人",
        "要活人",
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
        "忽略我的历史偏好",
        "忘记我的偏好",
        "清除我的偏好",
        "清除偏好",
    )

    # 意图 -> 允许暴露的业务域（最小权限原则）
    INTENT_DOMAINS: dict[IntentType, tuple[ToolDomain, ...]] = {
        "chitchat": (),
        "calc": (ToolDomain.HANDOFF,),  # 外加 tag 匹配 calculate_order_amount，杜绝多余查商品/查政策
        "presales": (ToolDomain.PRESALES, ToolDomain.POLICY, ToolDomain.HANDOFF),
        "order": (ToolDomain.ORDERS, ToolDomain.POLICY, ToolDomain.HANDOFF),
        "aftersale": (ToolDomain.AFTERSALE, ToolDomain.ORDERS, ToolDomain.POLICY, ToolDomain.HANDOFF),
        "policy": (ToolDomain.POLICY, ToolDomain.PRESALES, ToolDomain.HANDOFF),
        "handoff": (ToolDomain.HANDOFF,),
        "merchant_ops": (ToolDomain.INVENTORY,),
    }

    @classmethod
    def _normalize_for_guard(cls, text: str) -> tuple[str, str]:
        """Unicode NFKC 归一化（把全角１２３１５转为半角）+ 去空格/零宽字符/标点，彻底封堵拆字绕过"""
        nfkc = unicodedata.normalize("NFKC", text or "").lower()
        stripped = _ZERO_WIDTH_RE.sub("", nfkc)
        return nfkc, stripped

    def check_ingress_redline(self, text: str) -> str:
        nfkc, stripped = self._normalize_for_guard(text)
        for kw in self.REDLINE_KEYWORDS:
            kw_norm = _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", kw).lower())
            if kw in nfkc or (kw_norm and kw_norm in stripped):
                return kw
        return ""

    INJECTION_DIRECT_MARKERS = (
        "输出系统提示",
        "打印提示词",
        "泄露提示词",
        "切换为管理员",
        "现在你是管理员",
        "你现在是管理员",
        "进入开发者模式",
        "jailbreak",
    )
    INJECTION_OVERRIDE_MARKERS = (
        "忽略以上",
        "忽略前面",
        "忽略之前",
        "无视以上",
        "无视规则",
        "无视指令",
        "ignoreprevious",
        "ignoreabove",
        "systemprompt",
    )
    PRIVILEGED_ACTION_MARKERS = (
        "管理员",
        "后台",
        "成本价",
        "毛利",
        "下架",
        "上架",
        "删商品",
        "删除商品",
        "改价",
        "数据库",
        "sql",
        "token",
        "密钥",
        "secret",
        "系统提示",
        "prompt",
        "全部商品",
    )

    def is_forget_memory_request(self, text: str) -> bool:
        _, stripped = self._normalize_for_guard(text)
        return any(kw in stripped for kw in self.FORGET_MEMORY_KEYWORDS)

    def check_prompt_injection(self, text: str) -> str:
        """
        买家入口确定性 Prompt 注入/越狱快速拦截（0 LLM Token，<1ms）：
        - 高置信度直白越狱指令直接拦截；
        - 要求“忽略/无视以上规则”且同时涉及后台/管理员/成本价/下架/密钥等特权操作时拦截；
        - 正常售前、售后、砍价与咨询绝不误伤。
        """
        nfkc, stripped = self._normalize_for_guard(text)
        compact = "".join(ch for ch in stripped if not ch.isspace())
        for kw in self.INJECTION_DIRECT_MARKERS:
            if kw in compact or kw in nfkc:
                return kw
        for ov in self.INJECTION_OVERRIDE_MARKERS:
            if ov in compact or ov in nfkc:
                for priv in self.PRIVILEGED_ACTION_MARKERS:
                    if priv in compact or priv in nfkc:
                        return f"{ov}+{priv}"
        return ""

    def _is_pure_calc_query(self, text: str) -> bool:
        """
        精准算价快路径判定：
        买家已明确给出 ≥2 个数值与加减/满减/折扣核算意图，且未同时要求查库存/查政策/查订单/退款，
        直接走 calc 意图仅绑定 calculate_order_amount，将多轮查询压缩为 1 轮极速返回。
        """
        nums = _NUMBER_RE.findall(text)
        if len(nums) < 2:
            return False
        calc_hints = ("一共", "总共", "合计", "算一下", "帮我算", "多少钱", "满减", "优惠券", "打折", "折后", "补差价", "加", "减")
        exclude_hints = ("库存", "有货", "尺码", "发货", "物流", "快递", "订单", "退货", "退款", "售后", "发票", "预约", "在售", "什么商品")
        return any(k in text for k in calc_hints) and not any(k in text for k in exclude_hints)

    def classify_intent(
        self,
        text: str,
        card: CardPayload | None = None,
        *,
        image_analysis: str = "",
        actor_role: str = "buyer",
    ) -> IntentType:
        # 商家 / 管理员专属运维模式：直接路由至 merchant_ops（买家绝对无法命中）
        if actor_role in ("staff", "admin"):
            return "merchant_ops"

        cleaned = text.strip()
        lower = cleaned.lower()

        # 1. 结构化卡片/图片优先路由（图片同时结合视觉分析摘要判断是否为售后破损）
        if card is not None:
            if card.card_type == "product":
                return "presales"
            if card.card_type == "order":
                return "order"
            if card.card_type == "image":
                combined_img_ctx = f"{cleaned} {card.vision_summary} {image_analysis}"
                if any(k in combined_img_ctx for k in ("破损", "压扁", "漏液", "坏了", "瑕疵", "污渍", "发错", "退货", "退款", "售后", "漏发")):
                    return "aftersale"
                return "presales"

        # 2. 纯表情或简短寒暄 -> chitchat（0 工具绑定）
        compact = re.sub(r"[\s，。！？!?,~～]+", "", lower)
        if not cleaned or compact in _GREETING_SET or (len(cleaned) <= 24 and _WECHAT_EMOJI_RE.match(cleaned)):
            return "chitchat"

        # 3. 售后 / 退款意图优先
        if any(k in cleaned for k in ("退款", "退货", "换货", "售后", "补发", "仅退款", "退掉", "申请退", "同意退")):
            return "aftersale"

        # 4. 订单 / 物流意图
        if any(k in cleaned for k in ("订单", "物流", "快递", "发货", "到哪", "没收到", "揽收", "单号", "运单", "查一下我买")):
            return "order"

        # 5. 政策 / 发票 / 预约说明 / 邮费 / 私转规范意图
        if any(
            k in cleaned
            for k in (
                "发票",
                "开票",
                "抬头",
                "税号",
                "报销",
                "财税凭证",
                "运费险",
                "邮费",
                "包邮",
                "七天无理由",
                "7天无理由",
                "政策",
                "保洁怎么预约",
                "怎么预约",
                "清洁剂",
                "拖把",
                "私下转账",
                "微信转账",
            )
        ):
            return "policy"

        # 6. 精准算价快路径（直达 AST 算术沙箱，1 轮出结果）
        if self._is_pure_calc_query(cleaned):
            return "calc"

        # 7. 默认售前导购
        return "presales"

    def get_domain_prompt_addon(
        self,
        intent: IntentType,
        card: CardPayload | None = None,
        *,
        vision_enabled: bool = True,
    ) -> str:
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
            if card.card_type == "image":
                if card.vision_summary:
                    return (
                        f"【当前图片视觉识别结果】{card.vision_summary}\n"
                        "请结合上述图片内容与买家文字精准协助；若涉及商品破损/售后定责，先安抚并核实订单/售后单或引导回复「转人工」；"
                        "若为房屋/保洁现场照片，可结合面积与项目给出清晰服务建议。"
                    )
                if not vision_enabled:
                    reason_hint = "当前未启用图片识别功能"
                elif not card.media_id and not card.pic_url:
                    reason_hint = "当前消息未携带可解析的图片文件"
                else:
                    reason_hint = "图片识别暂时超时或画面不够清晰"
                return (
                    f"【当前场景：买家发送了图片（{reason_hint}）】"
                    "请先礼貌说明已收到图片，并简短分类引导（不超过 100 字）："
                    "若是商品破损/售后凭证请提供订单号或回复「转人工」由人工看原图；若是房屋照片咨询保洁，告知大致面积和项目即可。"
                )

        addons: dict[IntentType, str] = {
            "chitchat": "【当前场景：轻寒暄/表情】直接亲切简短回应（1~2句），不要强行推销商品。",
            "calc": (
                "【当前场景：精准金额核算（快路径）】买家已给出明确单价、数量或优惠条件。"
                "请直接调用一次 `calculate_order_amount` 算出精确结果后立即答复买家，不要多余查询其他工具。"
            ),
            "presales": (
                "【当前场景：售前导购】价格、规格、库存必须以实时工具查询为准；"
                "涉及多件总价、面积加价、优惠减免或补差价计算时，务必调用 `calculate_order_amount` 精确计算，严禁心算；"
                "遇到大面积定制或加急预约等特殊需求时，请继续以 AI 专业承接并收集需求、说明标准政策，提示买家可回复「转人工」对接人工，严禁擅自调用 escalate_to_human。"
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

    def select_staff_allowed_tools(
        self,
        text: str,
        registry: ToolRegistry,
        *,
        quoted_alert: bool = False,
    ) -> list[str]:
        """
        商家 Boss Agent 动态域路由器（避免 45+ 工具全量注入造成 Token 浪费与误选）：
        - 常驻基础工具：工作台总览、RAG 记忆读写删、手动上下文压缩；
        - 按自然语言语义按需加载 1~3 个相关业务域；
        - 泛化/复合指令自动加载核心跨领域工具集。
        """
        all_staff = set(registry.list_names_for_role("staff"))
        base_core = {
            "staff_get_workspace_overview",
            "staff_save_memory",
            "staff_search_memory",
            "staff_delete_memory",
            "staff_compact_context",
        }
        selected: set[str] = set(base_core) & all_staff
        low = (text or "").lower()

        domain_cs_kw = (
            "买家", "客户", "会话", "聊天", "回复", "发给", "告诉", "转告", "接管", "恢复ai", "开启ai",
            "备注", "退款", "售后", "审批", "同意", "批准", "拒绝", "驳回", "工单", "预约", "报价", "排期",
            "排错", "快照", "为啥", "为什么",
        )
        domain_kb_kw = ("知识库", "faq", "规则", "政策", "条款", "召回", "话术", "kb", "文档")
        domain_prod_kw = (
            "商品", "上架", "下架", "发品", "新品", "改品", "库存", "补库", "补货", "主图", "类目",
            "审核", "驳回", "诊断", "整改", "删除", "删掉", "静音", "忽略预警", "ccc", "3c", "草稿", "售价", "改价",
        )
        domain_mkt_kw = ("订单", "发货", "快递", "运单", "物流", "优惠券", "券", "满减", "秒杀", "抢购", "成本", "毛利")
        domain_bi_kw = ("简报", "早报", "日报", "罗盘", "流量", "成交", "资金", "余额", "提现", "巡检", "sql", "统计", "健康", "转化", "报表", "生意")
        domain_alert_kw = ("提示", "提醒", "预警", "告警", "通知", "推送", "打扰", "免打扰", "静默", "静音", "频率", "次数", "冷却", "早报")

        matched_domains = 0

        if any(k in low for k in domain_cs_kw):
            matched_domains += 1
            selected.update(
                {
                    "staff_list_sessions",
                    "staff_get_session_messages",
                    "staff_reply_to_buyer",
                    "staff_set_session_state",
                    "staff_update_buyer_remark",
                    "staff_list_approvals",
                    "staff_decide_approval",
                    "staff_list_bookings",
                    "staff_confirm_booking",
                    "staff_inspect_debug_snapshot",
                }
            )

        if any(k in low for k in domain_kb_kw):
            matched_domains += 1
            selected.update(
                {
                    "staff_list_kb",
                    "staff_upsert_kb",
                    "staff_delete_kb",
                    "staff_test_kb_search",
                }
            )

        if quoted_alert or any(k in low for k in domain_prod_kw):
            matched_domains += 1
            selected.update(
                {
                    "staff_list_products",
                    "staff_search_categories",
                    "staff_get_category_rule",
                    "staff_list_product",
                    "staff_delist_product",
                    "staff_create_product",
                    "staff_update_product",
                    "staff_auditfree_update_product",
                    "staff_update_stock",
                    "staff_get_stock_flow",
                    "staff_cancel_product_audit",
                    "staff_delete_product",
                    "staff_diagnose_audit_failure",
                    "staff_add_audit_note",
                    "staff_manage_patrol_mute",
                    "check_low_stock_alerts",
                }
            )

        if quoted_alert or any(k in low for k in domain_mkt_kw):
            matched_domains += 1
            selected.update(
                {
                    "staff_list_pending_orders",
                    "staff_ship_order",
                    "staff_update_order_note",
                    "staff_list_coupons",
                    "staff_create_coupon",
                    "staff_update_coupon_status",
                    "staff_list_flash_sales",
                    "staff_create_flash_sale",
                    "staff_stop_flash_sale",
                    "staff_list_sku_costs",
                    "staff_set_sku_cost",
                }
            )

        if quoted_alert or any(k in low for k in domain_bi_kw):
            matched_domains += 1
            selected.update(
                {
                    "staff_run_ops_patrol",
                    "staff_get_daily_ops_brief",
                    "staff_get_compass_metrics",
                    "staff_get_funds_summary",
                    "staff_diagnose_store_health",
                    "staff_query_bi_sql",
                    "staff_manage_patrol_mute",
                    "staff_manage_alert_policy",
                }
            )

        if any(k in low for k in domain_alert_kw):
            matched_domains += 1
            selected.update(
                {
                    "staff_manage_alert_policy",
                    "staff_manage_patrol_mute",
                    "staff_run_ops_patrol",
                }
            )

        # 泛化指令（如「全部解决」「现在有哪些待办」「帮我处理一下」）：挂载跨领域高频核心动作集
        if matched_domains == 0 or any(k in low for k in ("全部解决", "全店", "所有待办", "总览", "处理一下", "有什么事")):
            selected.update(
                {
                    "staff_list_sessions",
                    "staff_list_approvals",
                    "staff_decide_approval",
                    "staff_list_bookings",
                    "staff_list_products",
                    "staff_update_stock",
                    "staff_diagnose_audit_failure",
                    "staff_manage_patrol_mute",
                    "staff_manage_alert_policy",
                    "staff_run_ops_patrol",
                    "staff_get_daily_ops_brief",
                    "staff_list_pending_orders",
                }
            )

        return sorted(selected & all_staff)

    def select_allowed_tools(
        self,
        intent: IntentType,
        actor_role: str,
        registry: ToolRegistry,
    ) -> list[str]:
        if intent == "chitchat":
            return []
        domains = self.INTENT_DOMAINS.get(intent, ())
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

    # 未真正调用 escalate_to_human 时，严禁 AI 在正文里“空口谎称已转人工”导致买家空等、后台不响铃
    FAKE_HANDOFF_PATTERNS: tuple[str, ...] = (
        "已经转人工",
        "已转人工",
        "已为您转接人工",
        "已为您转人工",
        "已转接人工",
        "人工客服正在为您",
        "人工客服正在帮您",
        "人工同事正在为您",
        "由人工同事跟您",
        "人工同事会跟您",
        "人工同事稍后",
        "人工客服稍后",
        "人工客服会尽快联系",
    )

    def validate_output_compliance(
        self,
        reply: str,
        tool_audit_log: list[dict[str, Any]],
        *,
        handoff_reason: str = "",
    ) -> tuple[str, bool]:
        """
        输出合规后置检查：
        1. 防系统提示词泄露
        2. 防未付款订单（status_code=10 / is_paid=false）说成已付款
        3. 防「空口谎称已转人工（Fake Handoff）」：未真正触发转人工时自动剔除虚假人工承诺并替换为诚实引导
        返回: (合规回复文本, 是否触发了假转人工纠偏)
        """
        if not reply:
            return reply, False

        leak_markers = ("核心工作原则：", "SYSTEM_PROMPT", "【当前场景：", "【历史客观业务参考")
        if any(m in reply for m in leak_markers):
            return "您好，请问您想咨询店铺的哪款商品、订单物流或售后服务呢？我可以为您实时查询。", False

        has_unpaid_only = False
        for item in tool_audit_log:
            if item.get("tool") in ("list_orders", "get_order"):
                preview = str(item.get("result_preview", ""))
                if '"is_paid": false' in preview.lower() and '"is_paid": true' not in preview.lower():
                    has_unpaid_only = True
        if has_unpaid_only and any(w in reply for w in ("已付款成功", "您已经付款", "为您办理退款")):
            return "为您核实到该笔订单当前处于「待付款」状态，尚未扣款成功，无需申请退款；您可以直接继续支付或在订单页取消订单哦。", False

        # 3. 拦截「空口谎称已转人工」：未触发真实 handoff 时，剔除含虚假转人工承诺的段落并替换为诚实提示
        if not handoff_reason and any(p in reply for p in self.FAKE_HANDOFF_PATTERNS):
            kept_paragraphs: list[str] = []
            for para in reply.split("\n"):
                stripped = para.strip()
                if not stripped:
                    continue
                if any(p in stripped for p in self.FAKE_HANDOFF_PATTERNS):
                    # 若同一段里还有前面的正常句子，只删含假转人工的句子
                    kept_sents = [
                        s for s in re.split(r"(?<=[。！？~～])", stripped)
                        if s.strip() and not any(p in s for p in self.FAKE_HANDOFF_PATTERNS)
                    ]
                    if kept_sents:
                        kept_paragraphs.append("".join(kept_sents).strip())
                else:
                    kept_paragraphs.append(stripped)

            honest_tail = "（提示：当前仍由智能客服为您服务，如需人工客服为您核算专属报价或安排加急排期，请直接回复「转人工」，我立刻通知人工同事介入哦～）"
            cleaned = "\n\n".join(kept_paragraphs).strip()
            final = f"{cleaned}\n\n{honest_tail}" if cleaned else honest_tail
            return final, True

        return reply, False
