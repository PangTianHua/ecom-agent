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
    async def list_products(self, status: int | None = 5, page_size: int = 20) -> list[dict[str, Any]]:
        """获取店铺商品列表（默认 status=5 仅查在售；传 None 查全部状态供商家运维）"""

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

    # ---- 商家商品运营管理能力（staff / admin 专属）----

    async def get_product_detail(self, product_id: str, data_type: int = 3) -> dict[str, Any]:
        """查询商品线上+草稿完整详情（含 status / edit_status / 类目 / 属性 / SKU）"""
        return await self.get_product_stock(product_id)

    async def list_product(self, product_id: str) -> dict[str, Any]:
        """上架已有商品（默认不支持，由具体渠道覆写）"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持商品上架"}

    async def delist_product(self, product_id: str) -> dict[str, Any]:
        """下架已有商品（默认不支持，由具体渠道覆写）"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持商品下架"}

    async def list_authorized_categories(self, keyword: str = "") -> list[dict[str, Any]]:
        """查询店铺已开通的可发品叶子类目（含三级类目链与关键词筛选）"""
        return []

    async def get_category_rule(self, cat_id: str) -> dict[str, Any]:
        """查询指定叶子类目的发品规则（必填属性/可选属性/销售属性/保证金/品牌限制/资质要求）"""
        return {"ok": False, "errmsg": "当前渠道暂不支持查询类目规则"}

    async def get_default_logistics_and_address(self) -> dict[str, Any]:
        """查询店铺默认运费模板与默认发货/售后地址"""
        return {"default_template": None, "templates": [], "default_address": None, "addresses": []}

    async def upload_product_image(self, image_bytes: bytes, filename: str = "product.png") -> dict[str, Any]:
        """上传商品主图/详情图至平台图床，返回永久 img_url"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持上传商品图片"}

    async def create_product(self, payload: dict[str, Any]) -> dict[str, Any]:
        """新建并发布商品（支持自动补齐默认运费模板、售后地址、无品牌等字段）"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持新建商品"}

    async def update_product(self, product_id: str, patch: dict[str, Any], *, listing: int = 1) -> dict[str, Any]:
        """全量深合并修改商品（草稿+提审/上架）"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持修改商品"}

    async def update_product_auditfree(self, product_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        """免审更新在售商品线上字段（售价/库存/运费模板/售后地址/七天无理由等）"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持免审更新商品"}

    async def cancel_product_audit(self, product_id: str) -> dict[str, Any]:
        """撤回商品审核（edit_status=2 -> 1）"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持撤回商品审核"}

    async def delete_product(self, product_id: str) -> dict[str, Any]:
        """删除商品"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持删除商品"}

    async def update_product_stock(self, product_id: str, sku_id: str, diff_type: int, num: int) -> dict[str, Any]:
        """实时调整 SKU 库存（diff_type: 1=增加, 2=减少, 3=设置）"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持快速修改库存"}

    async def get_product_stock_flow(
        self, product_id: str, sku_id: str = "", *, days: int = 7, page_size: int = 20
    ) -> dict[str, Any]:
        """查询指定 SKU 库存变更流水"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持查询库存流水", "flows": []}

    # ---- v0.9.0 优惠券、限时抢购与订单履约 ----

    async def create_coupon(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持创建优惠券"}

    async def list_coupons(self, status: int = 2, page: int = 1, page_size: int = 20) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持查询优惠券", "coupons": []}

    async def update_coupon_status(self, coupon_id: str, status: int) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持更新优惠券状态"}

    async def create_flash_sale(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持创建限时抢购"}

    async def list_flash_sales(self, status: int | None = None, page_size: int = 20) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持查询限时抢购", "tasks": []}

    async def stop_flash_sale(self, task_id: str) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持停止限时抢购"}

    async def list_merchant_orders(
        self, status: int | None = 20, *, days: int = 7, page_size: int = 30
    ) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持商家全店订单列表", "orders": []}

    async def list_delivery_companies(self, ewaybill_only: bool = False) -> list[dict[str, Any]]:
        return []

    async def ship_order(
        self,
        order_id: str,
        *,
        deliver_type: int = 1,
        delivery_id: str = "",
        waybill_id: str = "",
        product_infos: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持订单发货"}

    async def update_order_merchant_notes(
        self, order_id: str, merchant_notes: str, *, tag_color: int | None = None
    ) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持更新商家备注"}

    # ---- v1.0.0 电商罗盘 BI 与资金结算 ----

    async def get_compass_shop_overall(self, ds: str = "") -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持罗盘店铺概览"}

    async def get_compass_product_list(self, ds: str = "", *, limit: int = 15, offset: int = 0) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持罗盘商品列表", "products": []}

    async def get_compass_product_data(self, product_id: str, ds: str = "") -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持罗盘单品数据"}

    async def get_funds_balance(self) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持查询账户余额"}

    async def get_funds_flow_list(self, *, days: int = 7, page_size: int = 15) -> dict[str, Any]:
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持查询资金流水", "flows": []}

    # ---- v1.0.1 审核失败诊断与发品前校验 ----

    async def get_product_restricted_info(self, product_ids: list[str]) -> dict[str, Any]:
        """查询商品受限场景信息（/channels/ec/product/getproductrestrictedinfo）"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持查询受限场景", "items": []}

    async def check_product_category_match(self, title: str, head_imgs: list[str], cat_id: str) -> dict[str, Any]:
        """检测商品类目是否错放（/channels/ec/product/category/classify req_type=2）"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持类目错放检测", "wrong_cat": False}

    async def category_precheck(self, cat_id: str = "") -> dict[str, Any]:
        """发品前店铺与类目权限/保证金校验（/channels/ec/product/categoryprecheck）"""
        return {"ok": False, "errcode": -1, "errmsg": "当前渠道暂不支持发品前校验", "all_pass": True, "fail_reasons": []}
