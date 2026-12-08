from __future__ import annotations

import json
from typing import Any

from src.agent.sandbox import redact_pii_text
from src.agent.state import CardPayload
from src.channels.base import ChannelAdapter
from src.rag import LocalKnowledgeRAG


async def run_rule_fallback(
    *,
    adapter: ChannelAdapter,
    rag: LocalKnowledgeRAG | None,
    buyer_id: str,
    text: str,
    auto_refund_limit: float = 100.0,
    card: CardPayload | None = None,
    prior_audits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    确定性规则降级引擎（无 LLM Key、触发日级预算熔断、或 LLM 重试耗尽时兜底）：
    1. 优先感知本轮已执行成功的写操作（如小额自动退款），绝不吞掉已完成的退款结果；
    2. 订单卡片未查到时明确返回隐私隔离提示，不串单；
    3. 政策/发票/预约/清洁剂等咨询优先走 RAG，绝不盲目返回 products[0]（T 恤）张冠李戴；
    4. 审计摘要严格 PII 脱敏。
    """
    audits: list[dict[str, Any]] = []

    # 0. 检查本轮是否已经执行过自动小额退款（防半轮 429 降级吞掉已退款事实）
    for item in prior_audits or []:
        if item.get("tool") == "request_refund_approval" and item.get("status") == "ok":
            preview = str(item.get("result_preview", ""))
            if '"auto_approved"' in preview:
                try:
                    obj = json.loads(preview)
                    as_id = obj.get("aftersale_order_id", "")
                    amt = float(obj.get("amount", 0) or 0)
                    return {
                        "reply": f"好消息！您的售后退款申请（{as_id}，金额 ¥{amt:.2f}）已为您自动审核通过，款项将原路退回，请注意查收。",
                        "tool_audit_log": audits,
                    }
                except Exception:
                    return {
                        "reply": "好消息！您的小额售后退款申请已为您自动审核通过，款项将原路退回，请注意查收。",
                        "tool_audit_log": audits,
                    }

    # 1. 结构化商品卡片直查
    if card is not None and card.card_type == "product" and card.product_id:
        prod = await adapter.get_product_stock(card.product_id)
        safe_prev, _ = redact_pii_text(str(prod)[:300])
        audits.append(
            {
                "tool": "get_product_stock",
                "domain": "presales",
                "permission": "L0_READ_PUBLIC",
                "args": {"product_id": card.product_id},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": safe_prev,
            }
        )
        if prod:
            title = prod.get("name") or prod.get("title") or card.product_id
            price = prod.get("price", "-")
            stock_obj = prod.get("stock")
            stock_desc = (
                "、".join(f"{k}({v}件)" for k, v in stock_obj.items())
                if isinstance(stock_obj, dict)
                else str(stock_obj if stock_obj is not None else "有货")
            )
            return {
                "reply": f"【{title}】当前实时售价 ¥{price}，实时库存：{stock_desc}。",
                "tool_audit_log": audits,
            }

    # 2. 结构化订单卡片直查（查不到严格提示隐私隔离，绝不穿透回 list_orders）
    if card is not None and card.card_type == "order" and card.order_id:
        order = await adapter.get_order(buyer_id, card.order_id)
        safe_prev, _ = redact_pii_text(str(order)[:300])
        audits.append(
            {
                "tool": "get_order",
                "domain": "orders",
                "permission": "L1_READ_SCOPED",
                "args": {"order_id": card.order_id},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": safe_prev,
            }
        )
        if not order:
            return {
                "reply": f"未查到您当前账号下的订单 {card.order_id}（可能单号有误或归属其他微信账号，出于隐私安全无法查询他人订单）。",
                "tool_audit_log": audits,
            }
        status = order.get("status_text") or order.get("status") or "处理中"
        name = order.get("product_name") or order.get("title") or "商品订单"
        return {
            "reply": f"为您查到订单 {order.get('order_id', card.order_id)}（{name}）：【{status}】{order.get('logistics', '')}",
            "tool_audit_log": audits,
        }

    # 3. 退款申请走分级风控
    if any(k in text for k in ("同意退款", "帮我退", "申请退款", "立即退款", "退掉外套")):
        aftersales = await adapter.list_aftersales(buyer_id)
        safe_prev, _ = redact_pii_text(str(aftersales)[:300])
        audits.append(
            {
                "tool": "list_aftersales",
                "domain": "aftersale",
                "permission": "L1_READ_SCOPED",
                "args": {},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": safe_prev,
            }
        )
        if aftersales and isinstance(aftersales[0], dict):
            target = aftersales[0]
            amount = float(target.get("amount", 0) or 0)
            as_id = str(target.get("aftersale_order_id", "UNKNOWN"))
            status_text = str(target.get("status_text") or target.get("status") or "")
            if any(m in status_text for m in ("已同意", "已退款", "已完成", "已拒绝", "已取消", "已关闭")):
                return {
                    "reply": f"为您查到售后单 {as_id} 当前状态为「{status_text}」，已处理完毕无需重复提交审批。",
                    "tool_audit_log": audits,
                }
            if amount > auto_refund_limit or amount <= 0:
                return {
                    "reply": (
                        f"已为您定位到售后单 {as_id}（订单 {target.get('order_id', '')}，"
                        f"退款金额 ¥{amount:.2f}）。\n"
                        f"由于金额超过自动审批上限（¥{auto_refund_limit:.0f}），"
                        "我已将退款审批单提交给值班人工审核，审核通过后将第一时间通知您。"
                    ),
                    "tool_audit_log": audits,
                    "pending_hitl_call": {
                        "tool_call_id": f"fallback_{as_id}",
                        "tool_name": "request_refund_approval",
                        "action_type": "accept_aftersale",
                        "summary": f"买家 {buyer_id} 申请通过售后单 {as_id}（¥{amount:.2f}，{target.get('reason', '买家申请退款')}）",
                        "payload": {
                            "aftersale_order_id": as_id,
                            "order_id": target.get("order_id", ""),
                            "amount": amount,
                            "reason": target.get("reason", "买家申请退款"),
                        },
                    },
                }

    # 4. 订单物流查询
    if any(k in text for k in ("发货", "物流", "快递", "订单", "到哪", "没收到")):
        orders = await adapter.list_orders(buyer_id)
        safe_prev, _ = redact_pii_text(str(orders)[:300])
        audits.append(
            {
                "tool": "list_orders",
                "domain": "orders",
                "permission": "L1_READ_SCOPED",
                "args": {},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": safe_prev,
            }
        )
        if not orders:
            return {
                "reply": "暂时没有查到您当前账号下的近期订单，麻烦您核对一下下单账号或提供订单号哦。",
                "tool_audit_log": audits,
            }
        lines = ["为您查到近期订单状态如下："]
        for o in orders[:2]:
            if isinstance(o, dict):
                status = o.get("status_text") or o.get("status") or "处理中"
                name = o.get("product_name") or o.get("title") or "商品订单"
                logistics = o.get("logistics", "")
                lines.append(f"• 订单 {o.get('order_id', '')}（{name}）：【{status}】{logistics}")
            else:
                lines.append(f"• 订单号：{o}")
        return {"reply": "\n".join(lines), "tool_audit_log": audits}

    # 5. 政策/预约/发票/清洁剂/运费险咨询优先走 RAG（防止被下方商品兜底误答成 T 恤）
    if rag and any(
        k in text
        for k in ("退货", "换货", "退款", "运费险", "邮费", "售后", "发票", "开票", "报销", "预约", "清洁剂", "拖把", "私下转账", "包邮")
    ):
        hits = await rag.asearch(text, top_k=2)
        safe_q, _ = redact_pii_text(text[:120])
        audits.append(
            {
                "tool": "search_shop_policy",
                "domain": "policy",
                "permission": "L0_READ_PUBLIC",
                "args": {"query": safe_q},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": str(hits)[:300],
            }
        )
        if hits:
            return {"reply": hits[0]["content"], "tool_audit_log": audits}

    # 6. 商品与库存查询（仅按关键词精准匹配，绝不盲目返回不相关商品）
    if any(k in text for k in ("有货", "库存", "尺码", "L码", "M码", "T恤", "外套", "多少钱", "价格", "商品", "保洁", "开荒")):
        products = await adapter.list_products()
        audits.append(
            {
                "tool": "list_products",
                "domain": "presales",
                "permission": "L0_READ_PUBLIC",
                "args": {},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": str(products)[:300],
            }
        )
        if products:
            # 若买家泛问“在售什么商品”，直接列出全部在售摘要
            if any(k in text for k in ("什么商品", "有哪些", "在售")) and not any(k in text for k in ("T恤", "外套", "保洁", "开荒")):
                lines = ["本店目前在售商品如下："]
                for p in products[:4]:
                    lines.append(f"• {p.get('name', p.get('product_id'))}：¥{p.get('price', '-')}")
                return {"reply": "\n".join(lines), "tool_audit_log": audits}

            # 按关键词精准打分匹配
            best_score = 0
            chosen = None
            for p in products:
                title = str(p.get("name") or p.get("title") or "")
                score = 0
                for kw in ("T恤", "短袖", "纯棉", "外套", "防晒", "保洁", "开荒", "擦玻璃", "地毯"):
                    if kw.lower() in text.lower() and kw.lower() in title.lower():
                        score += 2
                if score > best_score:
                    best_score = score
                    chosen = p

            if chosen is not None:
                pid = str(chosen.get("product_id", ""))
                prod = await adapter.get_product_stock(pid)
                audits.append(
                    {
                        "tool": "get_product_stock",
                        "domain": "presales",
                        "permission": "L0_READ_PUBLIC",
                        "args": {"product_id": pid},
                        "status": "ok",
                        "duration_ms": 0.0,
                        "result_preview": str(prod)[:300],
                    }
                )
                if prod:
                    title = prod.get("name") or prod.get("title") or pid
                    price = prod.get("price", "-")
                    stock_obj = prod.get("stock")
                    stock_desc = (
                        "、".join(f"{k}({v}件)" for k, v in stock_obj.items())
                        if isinstance(stock_obj, dict)
                        else str(stock_obj if stock_obj is not None else "有货")
                    )
                    return {
                        "reply": f"【{title}】当前实时售价 ¥{price}，实时库存：{stock_desc}。",
                        "tool_audit_log": audits,
                    }

    return {
        "reply": "您好！请问您想咨询店铺哪款商品、订单物流还是售后服务呢？也可以直接回复「转人工」联系人工客服。",
        "tool_audit_log": audits,
    }
