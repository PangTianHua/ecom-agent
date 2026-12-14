from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.storage import Storage


class MarginGuardrail:
    """
    确定性最低毛利硬护栏（纯 Python 数学核算，0 LLM Token）：
    - 仅当管理员为商品/SKU 配置了成本价（sku_costs 表）时生效；
    - 拦截任何导致「到手价 <= 成本价」或「毛利率 < 最低毛利底线」的改价、优惠券或限时抢购。
    """

    def __init__(self, storage: Storage | None, default_min_margin_pct: float = 15.0) -> None:
        self.storage = storage
        self.default_min_margin_pct = float(default_min_margin_pct)

    def check_price(
        self,
        product_id: str,
        effective_price_yuan: float,
        *,
        sku_id: str = "",
    ) -> dict[str, Any]:
        pid = str(product_id or "").strip()
        sid = str(sku_id or "").strip()
        if self.storage is None or not pid:
            return {"ok": True, "blocked": False, "configured": False}

        rec = self.storage.get_sku_cost(pid, sid)
        if not rec:
            return {"ok": True, "blocked": False, "configured": False}

        cost = float(rec["cost_yuan"])
        min_pct = float(rec.get("min_margin_pct", self.default_min_margin_pct))
        eff = round(float(effective_price_yuan), 2)
        margin_yuan = round(eff - cost, 2)
        margin_pct = round((eff - cost) / eff * 100.0, 2) if eff > 0 else -100.0
        min_safe_price = round(cost / max(1.0 - min_pct / 100.0, 0.01), 2)

        blocked = eff <= cost or margin_pct < min_pct
        errmsg = ""
        if blocked:
            errmsg = (
                f"触发最低毛利硬护栏：商品 {pid}"
                + (f" (SKU {sid})" if sid else "")
                + f" 到手价 ¥{eff:.2f}，成本 ¥{cost:.2f}，毛利率 {margin_pct:.1f}% < 最低要求 {min_pct:.1f}%（安全最低价 ¥{min_safe_price:.2f}）"
            )
        return {
            "ok": not blocked,
            "blocked": blocked,
            "configured": True,
            "product_id": pid,
            "sku_id": sid,
            "cost_yuan": cost,
            "effective_price_yuan": eff,
            "margin_yuan": margin_yuan,
            "margin_pct": margin_pct,
            "min_margin_pct": min_pct,
            "min_safe_price_yuan": min_safe_price,
            "errmsg": errmsg,
        }

    def check_skus_patch(self, product_id: str, skus_patch: list[dict[str, Any]]) -> dict[str, Any]:
        if self.storage is None or not skus_patch:
            return {"ok": True, "blocked": False, "violations": []}
        violations: list[dict[str, Any]] = []
        for item in skus_patch:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("sku_id") or "").strip()
            price_yuan: float | None = None
            if item.get("sale_price_yuan") is not None:
                price_yuan = float(item["sale_price_yuan"])
            elif item.get("sale_price") is not None:
                price_yuan = float(item["sale_price"]) / 100.0
            if price_yuan is None:
                continue
            res = self.check_price(product_id, price_yuan, sku_id=sid)
            if res.get("blocked"):
                violations.append(res)
        if violations:
            return {
                "ok": False,
                "blocked": True,
                "violations": violations,
                "errmsg": violations[0]["errmsg"],
            }
        return {"ok": True, "blocked": False, "violations": []}

    def check_coupon_discount(
        self,
        product_prices: dict[str, float],
        *,
        coupon_type: int,
        discount_fee_yuan: float = 0.0,
        discount_rate: float = 1.0,
        threshold_yuan: float = 0.0,
    ) -> dict[str, Any]:
        if self.storage is None or not product_prices:
            return {"ok": True, "blocked": False, "violations": []}
        violations: list[dict[str, Any]] = []
        is_discount_pct = coupon_type in (1, 3, 101, 103)
        for pid, base_price in product_prices.items():
            bp = float(base_price or 0.0)
            if bp <= 0:
                continue
            if is_discount_pct:
                eff_price = bp * float(discount_rate)
            else:
                if threshold_yuan > 0 and bp < threshold_yuan:
                    # 单件未达门槛时按凑单分摊比例估算有效折后价
                    eff_price = bp * max(0.0, (threshold_yuan - discount_fee_yuan) / threshold_yuan)
                else:
                    eff_price = max(0.0, bp - float(discount_fee_yuan))
            res = self.check_price(pid, eff_price)
            if res.get("blocked"):
                violations.append(res)
        if violations:
            return {
                "ok": False,
                "blocked": True,
                "violations": violations,
                "errmsg": f"优惠券折扣后将击穿毛利底线：{violations[0]['errmsg']}",
            }
        return {"ok": True, "blocked": False, "violations": []}
