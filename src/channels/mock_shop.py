from typing import Any

from src.channels.base import ChannelAdapter


class MockShopAdapter(ChannelAdapter):
    """
    本地 Mock 电商店铺适配器。
    与真实微信小店实现完全一致的 ChannelAdapter 接口，用于未开店前全流程联调与面试演示。
    """

    def __init__(self) -> None:
        self._products: dict[str, dict[str, Any]] = {
            "P001": {
                "product_id": "P001",
                "name": "重磅 280g 纯棉短袖 T 恤",
                "price": 89.0,
                "fabric": "100% 新疆精梳棉，不易变形不起球",
                "stock": {"S": 12, "M": 5, "L": 0, "XL": 8},
                "restock_note": "L 码预计 3 天后补货",
            },
            "P002": {
                "product_id": "P002",
                "name": "UPF50+ 冰丝防晒外套",
                "price": 159.0,
                "fabric": "凉感冰丝锦纶，透气防紫外线",
                "stock": {"M": 20, "L": 15, "XL": 9},
                "restock_note": "现货充足，16:00 前下单当天发",
            },
        }

        self._orders: dict[str, dict[str, Any]] = {
            "ORD20261206001": {
                "order_id": "ORD20261206001",
                "buyer_id": "buyer_demo_001",
                "product_id": "P001",
                "product_name": "重磅 280g 纯棉短袖 T 恤（白色 M 码）",
                "amount": 89.0,
                "status": "已发货",
                "logistics": "顺丰速运 SF1234567890（当前位于：杭州转运中心，预计明日送达）",
                "can_intercept": False,
            },
            "ORD20261206002": {
                "order_id": "ORD20261206002",
                "buyer_id": "buyer_demo_001",
                "product_id": "P002",
                "product_name": "UPF50+ 冰丝防晒外套（浅灰 L 码）",
                "amount": 159.0,
                "status": "待发货",
                "logistics": "仓库配货中，尚未揽收",
                "can_intercept": True,
            },
        }

        self._aftersales: dict[str, dict[str, Any]] = {
            "AS2026120601": {
                "aftersale_order_id": "AS2026120601",
                "order_id": "ORD20261206002",
                "buyer_id": "buyer_demo_001",
                "type": "仅退款（未发货）",
                "amount": 159.0,
                "status": "待商家审核",
                "reason": "尺码拍错了想重拍",
            }
        }

    @property
    def mode_name(self) -> str:
        return "mock"

    async def send_text(self, buyer_id: str, text: str) -> dict[str, Any]:
        # Mock 模式下消息已经落盘到 SQLite，由前端轮询展示，此处模拟 API 返回成功
        return {"errcode": 0, "errmsg": "ok (mock)", "touser": buyer_id, "length": len(text)}

    async def list_products(self) -> list[dict[str, Any]]:
        return list(self._products.values())

    async def get_product_stock(self, product_id: str) -> dict[str, Any]:
        return self._products.get(product_id, {})

    async def list_orders(self, buyer_id: str) -> list[dict[str, Any]]:
        # 严格身份隔离：仅返回归属本人的订单；仅 buyer_demo_* 演示账号可查看内置示例订单（绝不放行其他真实买家订单）
        matched = [o for o in self._orders.values() if o["buyer_id"] == buyer_id]
        if matched:
            return matched
        if buyer_id.startswith("buyer_demo_"):
            return [o for o in self._orders.values() if o["buyer_id"] == "buyer_demo_001"]
        return []

    async def get_order(self, buyer_id: str, order_id: str) -> dict[str, Any] | None:
        order = self._orders.get(order_id)
        if not order:
            return None
        if order["buyer_id"] == buyer_id:
            return order
        if buyer_id.startswith("buyer_demo_") and order["buyer_id"] == "buyer_demo_001":
            return order
        return None

    def _ensure_demo_buyer_aftersales(self, buyer_id: str) -> list[dict[str, Any]]:
        matched = [a for a in self._aftersales.values() if a["buyer_id"] == buyer_id]
        if matched:
            return matched
        if buyer_id.startswith("buyer_demo_") and buyer_id != "buyer_demo_001":
            suffix = buyer_id.replace("buyer_demo_", "")
            cloned_id = f"AS2026120601_{suffix}"
            self._aftersales[cloned_id] = {
                "aftersale_order_id": cloned_id,
                "order_id": "ORD20261206002",
                "buyer_id": buyer_id,
                "type": "仅退款（未发货）",
                "amount": 159.0,
                "status": "待商家审核",
                "reason": "尺码拍错了想重拍",
            }
            return [self._aftersales[cloned_id]]
        return []

    async def list_aftersales(self, buyer_id: str) -> list[dict[str, Any]]:
        return self._ensure_demo_buyer_aftersales(buyer_id)

    async def accept_aftersale(self, aftersale_order_id: str) -> dict[str, Any]:
        item = self._aftersales.get(aftersale_order_id)
        if not item:
            return {"errcode": 404, "errmsg": f"售后单 {aftersale_order_id} 不存在"}
        item["status"] = "已同意退款（退款原路退回中）"
        order = self._orders.get(item["order_id"])
        if order:
            order["status"] = "已取消退款"
        return {"errcode": 0, "errmsg": "ok", "aftersale": item}

    async def reject_aftersale(self, aftersale_order_id: str, reason: str) -> dict[str, Any]:
        item = self._aftersales.get(aftersale_order_id)
        if not item:
            return {"errcode": 404, "errmsg": f"售后单 {aftersale_order_id} 不存在"}
        item["status"] = f"已拒绝（原因：{reason}）"
        return {"errcode": 0, "errmsg": "ok", "aftersale": item}
