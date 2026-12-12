from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.channels.base import ChannelAdapter


class LowStockCheckArgs(BaseModel):
    threshold: int = Field(default=5, ge=0, le=1000, description="低库存预警阈值")


class AdjustStockExtensionArgs(BaseModel):
    product_id: str = Field(description="商品 ID")
    sku_id: str = Field(default="", description="SKU ID")
    delta: int = Field(description="库存增减量（正数补货，负数扣减）")
    reason: str = Field(default="商家库存调整", description="变更原因")


class StaffListProductsArgs(BaseModel):
    status: str = Field(
        default="all",
        description="按状态筛选：all(全部状态，默认) | 5(在售) | 11(自主下架) | 12(售罄下架) | 0(草稿)",
    )
    keyword: str = Field(default="", description="可选：按商品标题或 product_id 关键词筛选")


class StaffProductIdArgs(BaseModel):
    product_id: str = Field(description="目标商品 product_id")
    reason: str = Field(default="管理员指令操作", description="可选操作原因")


class StaffSearchCategoriesArgs(BaseModel):
    keyword: str = Field(default="", description="类目关键词（如 数据线、蓝牙耳机、支架、固态硬盘；留空返回本店全部已开通类目）")


class StaffCategoryRuleArgs(BaseModel):
    cat_id: str = Field(description="叶子类目 cat_id（来自 staff_search_categories）")


class StaffCreateProductArgs(BaseModel):
    title: str = Field(min_length=2, max_length=60, description="商品标题（最多 60 字）")
    short_title: str = Field(default="", max_length=20, description="短标题（最多 20 字）")
    cat_id: str = Field(description="店铺已开通的叶子类目 cat_id（来自 staff_search_categories）")
    skus_json: str = Field(
        description='SKU 列表 JSON 字符串，例：[{"spec_name":"规格","spec_value":"1.5米 曜石黑","sale_price_yuan":39.9,"stock_num":100}]',
    )
    attrs_json: str = Field(
        default="{}",
        description='商品属性 JSON 对象字符串（尽可能填满类目必填及选填属性，单选属性严格用合法枚举值），例：{"长度":"1.5米","产地":"中国大陆","保修期":"1年"}',
    )
    desc_text: str = Field(default="", description="商品详情图文卖点描述")
    aftersale_desc: str = Field(
        default="支持 7 天无理由退换货，质保期内质量问题免费换新，如有疑问随时联系在线客服。",
        description="售后说明",
    )
    weight_g: int = Field(default=200, ge=1, le=500000, description="商品毛重（克 g），默认 200")
    brand_id: str = Field(default="2100000000", description="品牌 ID，无品牌统一填 2100000000")
    seven_day_return: int = Field(default=1, ge=0, le=3, description="七天无理由：1=支持（默认），0=不支持")
    listing: int = Field(default=1, ge=0, le=1, description="1=创建后立即提交审核并上架（默认），0=仅保存草稿")


def register_inventory_tools(registry: ToolRegistry, adapter: ChannelAdapter) -> None:
    """
    商家商品与库存管理域工具（严格限定 allowed_roles=("staff", "admin")，对买家 buyer 彻底不可见且禁止调用）。
    """

    async def handle_low_stock_check(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        threshold = int(args.get("threshold", 5) or 5)
        products = await adapter.list_products(status=5)
        alerts: list[dict[str, Any]] = []
        for p in products:
            pid = str(p.get("product_id", ""))
            detail = await adapter.get_product_stock(pid)
            stock_info = detail.get("stock")
            if isinstance(stock_info, dict):
                low_skus = {k: v for k, v in stock_info.items() if isinstance(v, (int, float)) and v <= threshold}
                if low_skus:
                    alerts.append({"product_id": pid, "name": detail.get("name", pid), "low_skus": low_skus})
        return {"threshold": threshold, "alert_count": len(alerts), "alerts": alerts}

    async def handle_staff_list_products(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        raw_status = str(args.get("status", "all") or "all").strip().lower()
        status_val: int | None = None if raw_status in ("", "all") else int(raw_status)
        keyword = str(args.get("keyword") or "").strip().lower()
        items = await adapter.list_products(status=status_val, page_size=30)
        if keyword:
            items = [
                p for p in items
                if keyword in str(p.get("name") or "").lower() or keyword in str(p.get("product_id") or "").lower()
            ]
        compact = [
            {
                "product_id": p.get("product_id"),
                "name": p.get("name"),
                "status": p.get("status"),
                "sale_status": p.get("sale_status"),
                "edit_status_text": p.get("edit_status_text", ""),
                "price_yuan": p.get("price_yuan", p.get("price", 0.0)),
                "total_stock": p.get("total_stock", 0),
                "skus_count": len(p.get("skus") or []),
            }
            for p in items
        ]
        return {"count": len(compact), "products": compact}

    async def handle_staff_get_product_detail(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        detail = await adapter.get_product_detail(pid, data_type=3)
        if not detail:
            return {"ok": False, "errmsg": f"未找到商品 {pid}"}
        return detail

    async def handle_staff_list_product(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        res = await adapter.list_product(pid)
        res["action"] = "listing"
        res["reason"] = str(args.get("reason") or "")
        return res

    async def handle_staff_delist_product(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        res = await adapter.delist_product(pid)
        res["action"] = "delisting"
        res["reason"] = str(args.get("reason") or "")
        return res

    async def handle_staff_search_categories(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        kw = str(args.get("keyword") or "").strip()
        cats = await adapter.list_authorized_categories(keyword=kw)
        if not cats and kw:
            all_cats = await adapter.list_authorized_categories(keyword="")
            return {
                "keyword": kw,
                "count": 0,
                "categories": [],
                "all_authorized_categories": all_cats[:35],
                "tip": f"未精确命中「{kw}」，已列出本店全部 {len(all_cats)} 个已开通类目，请直接从中选取最贴近的 cat_id 调 staff_get_category_rule。",
            }
        return {
            "keyword": kw,
            "count": len(cats),
            "categories": cats[:35],
            "tip": "以上均为本店已开通发品权限的叶子类目，请从中选择 cat_id 再调 staff_get_category_rule 获取必填属性。",
        }

    async def handle_staff_get_category_rule(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        cid = str(args.get("cat_id") or "").strip()
        rule = await adapter.get_category_rule(cid)
        defaults = await adapter.get_default_logistics_and_address()
        rule["default_template"] = defaults.get("default_template")
        rule["default_address"] = defaults.get("default_address")
        return rule

    async def handle_staff_create_product(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        head_imgs = [str(u).strip() for u in (args.get("head_imgs") or []) if str(u).strip()]
        if not head_imgs and ctx.staged_images:
            head_imgs = list(ctx.staged_images)
        if len(head_imgs) < 3:
            return {
                "ok": False,
                "missing_fields": ["head_imgs"],
                "current_images_count": len(head_imgs),
                "errmsg": f"微信小店要求至少 3 张不重复商品主图（当前仅有 {len(head_imgs)} 张）。请提醒管理员直接在飞书发图或到工作台上传补足至少 3 张主图后再发品。",
            }

        desc_imgs = [str(u).strip() for u in (args.get("desc_imgs") or []) if str(u).strip()]
        if not desc_imgs:
            desc_imgs = head_imgs[:3]

        raw_skus = args.get("skus_json") if args.get("skus_json") is not None else args.get("skus")
        if isinstance(raw_skus, str):
            try:
                skus_in = json.loads(raw_skus)
            except Exception as exc:
                return {"ok": False, "errmsg": f"skus_json 不是合法 JSON：{exc}"}
        else:
            skus_in = raw_skus or []
        if not isinstance(skus_in, list) or not skus_in:
            return {"ok": False, "missing_fields": ["skus_json"], "errmsg": "至少需要配置 1 个 SKU（含售价和库存）"}

        skus_payload: list[dict[str, Any]] = []
        for idx, sku in enumerate(skus_in):
            if not isinstance(sku, dict):
                continue
            raw_price = sku.get("sale_price_yuan")
            if raw_price is None and sku.get("sale_price") is not None:
                price_cents = int(sku.get("sale_price"))
            else:
                price_cents = int(round(float(raw_price or 0) * 100))
            if price_cents <= 0:
                return {"ok": False, "missing_fields": ["skus.sale_price_yuan"], "errmsg": f"第 {idx + 1} 个 SKU 售价必须大于 0"}
            sku_attrs = [
                {"attr_key": str(a.get("attr_key") or "").strip(), "attr_value": str(a.get("attr_value") or "").strip()}
                for a in (sku.get("sku_attrs") or [])
                if isinstance(a, dict) and a.get("attr_key") and a.get("attr_value")
            ]
            if not sku_attrs:
                sname = str(sku.get("spec_name") or "规格").strip() or "规格"
                sval = str(sku.get("spec_value") or "").strip() or (f"标准款{idx + 1}" if len(skus_in) > 1 else "标准款")
                sku_attrs = [{"attr_key": sname, "attr_value": sval}]
            sku_item: dict[str, Any] = {
                "sale_price": price_cents,
                "stock_num": int(sku.get("stock_num", 0)),
                "thumb_img": str(sku.get("thumb_img") or "").strip() or head_imgs[0],
                "sku_attrs": sku_attrs,
            }
            if sku.get("sku_code"):
                sku_item["sku_code"] = str(sku["sku_code"]).strip()[:100]
            skus_payload.append(sku_item)

        raw_attrs = args.get("attrs_json") if args.get("attrs_json") is not None else args.get("attrs")
        if isinstance(raw_attrs, str):
            try:
                raw_attrs = json.loads(raw_attrs) if raw_attrs.strip() else {}
            except Exception as exc:
                return {"ok": False, "errmsg": f"attrs_json 不是合法 JSON：{exc}"}
        raw_attrs = raw_attrs or {}
        if isinstance(raw_attrs, dict):
            attrs_payload = [
                {"attr_key": str(k).strip(), "attr_value": str(v).strip()}
                for k, v in raw_attrs.items()
                if str(k).strip() and str(v).strip()
            ]
        else:
            attrs_payload = [
                {"attr_key": str(a.get("attr_key") or "").strip(), "attr_value": str(a.get("attr_value") or "").strip()}
                for a in raw_attrs
                if isinstance(a, dict) and a.get("attr_key") and a.get("attr_value")
            ]

        cat_id = str(args.get("cat_id") or "").strip()
        payload: dict[str, Any] = {
            "title": str(args.get("title") or "").strip()[:60],
            "short_title": str(args.get("short_title") or "").strip()[:20],
            "cats": [{"cat_id": cat_id}],
            "head_imgs": head_imgs[:9],
            "desc_info": {
                "imgs": desc_imgs[:20],
                "desc": str(args.get("desc_text") or "").strip(),
            },
            "attrs": attrs_payload,
            "skus": skus_payload,
            "express_info": {"weight": int(args.get("weight_g", 200) or 200)},
            "aftersale_desc": str(args.get("aftersale_desc") or "").strip(),
            "brand_id": str(args.get("brand_id") or "2100000000").strip(),
            "deliver_method": 0,
            "extra_service": {"seven_day_return": int(args.get("seven_day_return", 1))},
            "listing": int(args.get("listing", 1)),
        }
        return await adapter.create_product(payload)

    async def handle_adjust_stock_stub(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        return {"status": "extension_not_enabled", "message": "库存写接口为预留扩展位，接入微信小店 stock/update 后启用"}

    registry.register(
        ToolSpec(
            name="staff_list_products",
            description="[商家专属] 查询店铺全部状态商品（在售/自主下架/售罄/草稿），支持关键词筛选。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=StaffListProductsArgs,
            handler=handle_staff_list_products,
            allowed_roles=("staff", "admin"),
            enabled=True,
            tags=("inventory", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_get_product_detail",
            description="[商家专属] 查询指定商品的线上+草稿完整详情（含 status、edit_status、属性、SKU、运费模板）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=StaffProductIdArgs,
            handler=handle_staff_get_product_detail,
            allowed_roles=("staff", "admin"),
            enabled=True,
            tags=("inventory", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_list_product",
            description="[商家专属] 将指定已有商品立即上架（含前置状态机校验与缓存失效）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=StaffProductIdArgs,
            handler=handle_staff_list_product,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=True,
            timeout_s=15.0,
            tags=("inventory", "write", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_delist_product",
            description="[商家专属] 将指定在售商品立即自主下架（含前置状态机校验与缓存失效）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=StaffProductIdArgs,
            handler=handle_staff_delist_product,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=True,
            timeout_s=15.0,
            tags=("inventory", "write", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_search_categories",
            description="[商家专属] 搜索本店已开通发品权限的叶子类目（返回 cat_id 与三级类目路径）。发新品前必先调用。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=StaffSearchCategoriesArgs,
            handler=handle_staff_search_categories,
            allowed_roles=("staff", "admin"),
            enabled=True,
            timeout_s=30.0,
            tags=("inventory", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_get_category_rule",
            description="[商家专属] 查询指定叶子类目的全部必填/选填属性及可选值、销售属性、保证金与店铺默认运费模板/地址。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=StaffCategoryRuleArgs,
            handler=handle_staff_get_category_rule,
            allowed_roles=("staff", "admin"),
            enabled=True,
            timeout_s=30.0,
            tags=("inventory", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_create_product",
            description="[商家专属] 新建并发布商品（自动补齐默认运费模板、默认售后地址与无品牌ID；主图留空自动使用暂存图；默认 listing=1 立即提审上架）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=StaffCreateProductArgs,
            handler=handle_staff_create_product,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=True,
            timeout_s=20.0,
            tags=("inventory", "write", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="check_low_stock_alerts",
            description="[商家管理] 巡检店铺低库存商品与缺货 SKU（仅限 staff/admin 角色）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=LowStockCheckArgs,
            handler=handle_low_stock_check,
            allowed_roles=("staff", "admin"),
            enabled=True,
            extension_slot=True,
            tags=("inventory", "staff_only", "extension", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="adjust_sku_stock",
            description="[商家管理扩展位] 调整指定 SKU 库存（高危写操作，仅限 staff/admin 且强制 HITL 审批）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L3_WRITE_HITL,
            args_schema=AdjustStockExtensionArgs,
            handler=handle_adjust_stock_stub,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=False,
            extension_slot=True,
            tags=("inventory", "write", "staff_only", "extension"),
        )
    )
