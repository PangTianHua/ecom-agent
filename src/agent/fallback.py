from __future__ import annotations

from typing import Any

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
) -> dict[str, Any]:
    """
    确定性规则降级引擎（无 LLM Key、触发日级预算熔断、或 LLM 重试耗尽时兜底），确保线上零宕机。
    返回字段: reply, tool_audit_log, pending_hitl_call (optional)
    """
    audits: list[dict[str, Any]] = []

    if card is not None and card.card_type == "product" and card.product_id:
        prod = await adapter.get_product_stock(card.product_id)
        audits.append(
            {
                "tool": "get_product_stock",
                "domain": "presales",
                "permission": "L0_READ_PUBLIC",
                "args": {"product_id": card.product_id},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": str(prod)[:300],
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

    if card is not None and card.card_type == "order" and card.order_id:
        order = await adapter.get_order(buyer_id, card.order_id)
        audits.append(
            {
                "tool": "get_order",
                "domain": "orders",
                "permission": "L1_READ_SCOPED",
                "args": {"order_id": card.order_id},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": str(order)[:300],
            }
        )
        if order:
            status = order.get("status_text") or order.get("status") or "处理中"
            name = order.get("product_name") or order.get("title") or "商品订单"
            return {
                "reply": f"为您查到订单 {order.get('order_id', card.order_id)}（{name}）：【{status}】{order.get('logistics', '')}",
                "tool_audit_log": audits,
            }

    if any(k in text for k in ("同意退款", "帮我退", "申请退款", "立即退款", "退掉外套")):
        aftersales = await adapter.list_aftersales(buyer_id)
        audits.append(
            {
                "tool": "list_aftersales",
                "domain": "aftersale",
                "permission": "L1_READ_SCOPED",
                "args": {},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": str(aftersales)[:300],
            }
        )
        if aftersales and isinstance(aftersales[0], dict):
            target = aftersales[0]
            amount = float(target.get("amount", 0) or 0)
            as_id = str(target.get("aftersale_order_id", "UNKNOWN"))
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

    if any(k in text for k in ("发货", "物流", "快递", "订单", "到哪", "没收到")):
        orders = await adapter.list_orders(buyer_id)
        audits.append(
            {
                "tool": "list_orders",
                "domain": "orders",
                "permission": "L1_READ_SCOPED",
                "args": {},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": str(orders)[:300],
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

    if any(k in text for k in ("有货", "库存", "尺码", "L码", "M码", "T恤", "外套", "多少钱", "价格", "商品", "保洁", "服务")):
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
            chosen = products[0]
            for p in products:
                title = str(p.get("name") or p.get("title") or "")
                if title and any(tok and tok in text for tok in (title, "外套" if "外套" in title else "")):
                    chosen = p
                    break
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
                if isinstance(stock_obj, dict):
                    stock_desc = "、".join(f"{k}({v}件)" for k, v in stock_obj.items()) or "暂无规格库存"
                else:
                    stock_desc = str(stock_obj if stock_obj is not None else "有货")
                return {
                    "reply": f"【{title}】当前实时售价 ¥{price}，实时库存：{stock_desc}。",
                    "tool_audit_log": audits,
                }

    if rag and any(k in text for k in ("退货", "换货", "退款", "运费险", "售后", "发票", "预约", "保洁")):
        hits = rag.search(text, top_k=2)
        audits.append(
            {
                "tool": "search_shop_policy",
                "domain": "policy",
                "permission": "L0_READ_PUBLIC",
                "args": {"query": text},
                "status": "ok",
                "duration_ms": 0.0,
                "result_preview": str(hits)[:300],
            }
        )
        if hits:
            return {"reply": hits[0]["content"], "tool_audit_log": audits}

    return {
        "reply": "您好！请问您想咨询店铺哪款商品、订单物流还是售后服务呢？也可以直接回复「转人工」联系人工客服。",
        "tool_audit_log": audits,
    }
