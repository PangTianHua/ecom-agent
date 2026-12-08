from abc import ABC, abstractmethod
from typing import Any


class ChannelAdapter(ABC):
    """
    多电商平台渠道适配抽象层。
    当前实现：WeChatShopAdapter（真实微信小店）与 MockShopAdapter（本地模拟）。
    后续扩展淘宝 / 抖店 / 拼多多时，只需新增对应实现类，Agent 核心逻辑零改动。
    """

    @property
    @abstractmethod
    def mode_name(self) -> str:
        """返回渠道运行模式描述（如 mock / wechat_live）"""

    @abstractmethod
    async def send_text(self, buyer_id: str, text: str) -> dict[str, Any]:
        """向买家发送文本消息"""

    @abstractmethod
    async def list_products(self) -> list[dict[str, Any]]:
        """获取店铺商品列表"""

    @abstractmethod
    async def get_product_stock(self, product_id: str) -> dict[str, Any]:
        """查询商品实时库存与价格"""

    @abstractmethod
    async def list_orders(self, buyer_id: str) -> list[dict[str, Any]]:
        """按买家身份隔离查询其订单列表"""

    @abstractmethod
    async def get_order(self, buyer_id: str, order_id: str) -> dict[str, Any] | None:
        """查询单个订单详情（强制校验 buyer_id 归属）"""

    @abstractmethod
    async def list_aftersales(self, buyer_id: str) -> list[dict[str, Any]]:
        """查询买家的售后单列表"""

    @abstractmethod
    async def accept_aftersale(self, aftersale_order_id: str) -> dict[str, Any]:
        """同意售后申请（高危写操作，需经审批或规则放行）"""

    @abstractmethod
    async def reject_aftersale(self, aftersale_order_id: str, reason: str) -> dict[str, Any]:
        """拒绝售后申请（高危写操作）"""

    async def download_media(self, media_id: str) -> bytes | None:
        """按 media_id 下载买家发送的临时图片素材（默认不支持，由真实微信小店适配器覆写）"""
        return None
