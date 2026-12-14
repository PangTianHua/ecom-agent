from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from src.agent.margin_guard import MarginGuardrail
from src.channels.base import ChannelAdapter

if TYPE_CHECKING:
    from src.storage import Storage


async def build_daily_ops_brief(
    storage: Storage,
    adapter: ChannelAdapter,
    *,
    ds: str = "",
    days: int = 7,
    low_stock_threshold: int = 5,
    unshipped_alert_hours: float = 24.0,
) -> dict[str, Any]:
    """
    聚合微信罗盘 T+1 经营数据、资金账户余额、实时待发货订单、在售低库存与本地客服 AI 指标，
    生成结构化经营简报（单路接口权限不足或异常时优雅降级，绝不整体崩溃）。
    """
    compass_res, prod_list_res, funds_res, pending_res, online_prods = await asyncio.gather(
        adapter.get_compass_shop_overall(ds=ds),
        adapter.get_compass_product_list(ds=ds, limit=5),
        adapter.get_funds_balance(),
        adapter.list_merchant_orders(status=20, days=7, page_size=30),
        adapter.list_products(status=5, page_size=30),
        return_exceptions=True,
    )

    compass = compass_res if isinstance(compass_res, dict) else {"ok": False, "errmsg": str(compass_res)}
    prod_list = prod_list_res if isinstance(prod_list_res, dict) else {"ok": False, "products": []}
    funds = funds_res if isinstance(funds_res, dict) else {"ok": False, "errmsg": str(funds_res)}
    pending = pending_res if isinstance(pending_res, dict) else {"ok": False, "orders": []}
    products = online_prods if isinstance(online_prods, list) else []

    now = time.time()
    cutoff = now - float(unshipped_alert_hours) * 3600.0
    pending_orders = pending.get("orders") or []
    overdue_count = sum(1 for o in pending_orders if int(o.get("create_time", 0) or 0) > 0 and int(o.get("create_time", 0)) <= cutoff)

    low_stock_count = 0
    for p in products:
        stock_map = p.get("stock") or {}
        if any(isinstance(v, (int, float)) and v <= low_stock_threshold for v in stock_map.values()):
            low_stock_count += 1

    analytics = storage.get_analytics_summary(days=days)
    sess = analytics.get("sessions") or {}
    lat = analytics.get("latency") or {}
    p50_s = round(float(lat.get("p50_ms", 0.0) or 0.0) / 1000.0, 2)
    avg_s = round(float(lat.get("avg_ms", 0.0) or 0.0) / 1000.0, 2)

    lines: list[str] = []
    if compass.get("ok"):
        lines.append(
            f"**📊 店铺成交（T+1 {compass.get('ds', '')}）**：GMV ¥{compass.get('pay_gmv_yuan', 0.0):.2f} ｜ "
            f"成交人数 {compass.get('pay_uv', 0)} ｜ 订单 {compass.get('pay_order_cnt', 0)} ｜ "
            f"转化率 {compass.get('conversion_rate_pct', 0.0)}% ｜ 退款率 {compass.get('refund_rate_pct', 0.0)}%"
        )
    else:
        lines.append(f"**📊 店铺罗盘（T+1）**：暂无数据（{compass.get('errmsg', '未开通或无权限')}）")

    if funds.get("ok"):
        lines.append(
            f"**💰 资金账户**：可提现余额 **¥{funds.get('available_yuan', 0.0):.2f}** ｜ 待结算 ¥{funds.get('pending_yuan', 0.0):.2f}"
        )

    lines.append(
        f"**📦 履约与库存**：待发货 **{len(pending_orders)}** 笔（超时>{unshipped_alert_hours:.0f}h：**{overdue_count}** 笔）｜ "
        f"在售商品 {len(products)} 款（低库存预警：**{low_stock_count}** 款）"
    )
    lines.append(
        f"**🤖 智能客服（近{days}天）**：总会话 {sess.get('total', 0)} ｜ AI 独立解决率 **{sess.get('ai_resolved_rate', 0.0)}%** ｜ "
        f"平均响应 {avg_s}s（P50 {p50_s}s）"
    )

    top_products = (prod_list.get("products") or [])[:3]
    if top_products:
        top_str = "；".join(f"{p.get('title') or p.get('product_id')} (¥{p.get('pay_gmv_yuan', 0.0):.2f})" for p in top_products)
        lines.append(f"**🏆 热销单品**：{top_str}")

    return {
        "ok": True,
        "ds": compass.get("ds", ds),
        "compass_overall": compass,
        "top_products": top_products,
        "funds_balance": funds,
        "fulfillment": {
            "pending_orders_count": len(pending_orders),
            "overdue_orders_count": overdue_count,
            "online_products_count": len(products),
            "low_stock_count": low_stock_count,
        },
        "customer_service": {
            "sessions_total": sess.get("total", 0),
            "ai_resolved_rate": sess.get("ai_resolved_rate", 0.0),
            "handoff_rate": sess.get("handoff_rate", 0.0),
            "avg_latency_s": avg_s,
            "p50_latency_s": p50_s,
        },
        "brief_markdown": "\n".join(lines),
    }


async def diagnose_store_health(
    storage: Storage,
    adapter: ChannelAdapter,
    *,
    ds: str = "",
    refund_rate_threshold_pct: float = 15.0,
    min_margin_pct: float = 15.0,
    low_stock_threshold: int = 5,
) -> dict[str, Any]:
    """
    店铺只读健康诊断（高退款、高流量低转化、毛利风险、低库存缺货），输出可执行优化建议（绝不自动改店）。
    """
    prod_list_res, online_prods = await asyncio.gather(
        adapter.get_compass_product_list(ds=ds, limit=30),
        adapter.list_products(status=5, page_size=30),
        return_exceptions=True,
    )
    compass_prods = (prod_list_res.get("products") or []) if isinstance(prod_list_res, dict) else []
    products = online_prods if isinstance(online_prods, list) else []
    guard = MarginGuardrail(storage, default_min_margin_pct=min_margin_pct)

    findings: list[dict[str, Any]] = []

    for cp in compass_prods:
        pid = str(cp.get("product_id") or "")
        title = str(cp.get("title") or pid)
        refund_pct = float(cp.get("pay_refund_ratio_pct", 0.0) or 0.0)
        click_uv = int(cp.get("product_click_uv", 0) or 0)
        conv_pct = float(cp.get("conversion_rate_pct", 0.0) or 0.0)
        if refund_pct >= refund_rate_threshold_pct:
            findings.append(
                {
                    "type": "high_refund",
                    "severity": "HIGH",
                    "product_id": pid,
                    "title": title,
                    "metric": f"退款率 {refund_pct:.1f}% >= {refund_rate_threshold_pct:.1f}%",
                    "proposal": "建议核查商品详情尺码/材质描述是否与实物一致，并排查近期售后退货原因。",
                }
            )
        if click_uv >= 20 and conv_pct < 1.0:
            findings.append(
                {
                    "type": "low_conversion",
                    "severity": "MEDIUM",
                    "product_id": pid,
                    "title": title,
                    "metric": f"点击人数 {click_uv}，转化率仅 {conv_pct:.2f}% (<1%)",
                    "proposal": "建议优化前 3 张主图卖点对比，或配置小额满减优惠券提升下单转化。",
                }
            )

    for p in products:
        pid = str(p.get("product_id") or "")
        title = str(p.get("name") or pid)
        price_yuan = float(p.get("price_yuan", p.get("price", 0.0)) or 0.0)
        if price_yuan > 0:
            mres = guard.check_price(pid, price_yuan)
            if mres.get("configured") and mres.get("blocked"):
                findings.append(
                    {
                        "type": "margin_risk",
                        "severity": "HIGH",
                        "product_id": pid,
                        "title": title,
                        "metric": f"当前标价 ¥{price_yuan:.2f}，毛利率 {mres.get('margin_pct')}% < 底线 {mres.get('min_margin_pct')}%",
                        "proposal": f"建议通过免审改价将售价回调至安全最低价 ¥{mres.get('min_safe_price_yuan'):.2f} 以上。",
                    }
                )
        stock_map = p.get("stock") or {}
        low_skus = {k: v for k, v in stock_map.items() if isinstance(v, (int, float)) and v <= low_stock_threshold}
        if low_skus:
            findings.append(
                {
                    "type": "low_stock",
                    "severity": "MEDIUM",
                    "product_id": pid,
                    "title": title,
                    "metric": f"低库存 SKU：{low_skus}",
                    "proposal": "建议及时补货并调用更新库存接口，防止热门规格售罄下架。",
                }
            )

    return {
        "ok": True,
        "ds": (prod_list_res.get("ds", ds) if isinstance(prod_list_res, dict) else ds),
        "issue_count": len(findings),
        "findings": findings,
        "summary": (
            f"共发现 {len(findings)} 项可优化运营项"
            if findings
            else "当前店铺在售商品转化、退款率、毛利与库存状态均健康"
        ),
    }
