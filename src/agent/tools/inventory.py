from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from src.agent.audit_diagnoser import build_product_audit_diagnosis
from src.agent.compliance import ProductComplianceChecker
from src.agent.margin_guard import MarginGuardrail
from src.agent.permissions import PermissionLevel, ToolDomain
from src.agent.product_kb_sync import remove_product_from_rag, sync_product_to_rag
from src.agent.state import BuyerRuntimeContext
from src.agent.tools.registry import ToolRegistry, ToolSpec
from src.channels.base import ChannelAdapter
from src.rag import LocalKnowledgeRAG

if TYPE_CHECKING:
    from src.storage import Storage


class LowStockCheckArgs(BaseModel):
    threshold: int = Field(default=5, ge=0, le=1000, description="低库存预警阈值")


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
    express_template_id: str = Field(default="", description="可选：自定义运费模板 ID（留空自动用店铺默认模板）")
    after_sale_address_id: str = Field(default="", description="可选：自定义售后退货地址 ID（留空自动用店铺默认地址）")
    deliver_method: int = Field(default=0, ge=0, le=3, description="发货方式：0=快递发货（默认），1=无需快递（手机号），3=无需快递（可选账号）")


class StaffComplianceCheckArgs(BaseModel):
    title: str = Field(default="", description="商品标题")
    short_title: str = Field(default="", description="短标题")
    desc_text: str = Field(default="", description="商品详情文案")
    aftersale_desc: str = Field(default="", description="售后说明")
    attrs_json: str = Field(default="{}", description="商品属性 JSON")
    skus_json: str = Field(default="[]", description="SKU 列表 JSON")


class StaffUpdateProductArgs(BaseModel):
    product_id: str = Field(description="目标商品 product_id")
    title: str | None = Field(default=None, description="可选：新商品标题（最多 60 字）")
    short_title: str | None = Field(default=None, description="可选：新短标题（最多 20 字）")
    desc_text: str | None = Field(default=None, description="可选：新详情图文卖点描述")
    aftersale_desc: str | None = Field(default=None, description="可选：新售后说明")
    attrs_json: str | None = Field(default=None, description="可选：增量合并的属性 JSON 对象（仅更新传入属性，保留原有属性）")
    skus_patch_json: str | None = Field(
        default=None,
        description='可选：SKU 增量修改 JSON 数组，例：[{"sku_id":"123","sale_price_yuan":49.9,"stock_num":80}]',
    )
    weight_g: int | None = Field(default=None, ge=1, le=500000, description="可选：新毛重（克）")
    express_template_id: str | None = Field(default=None, description="可选：新运费模板 ID")
    after_sale_address_id: str | None = Field(default=None, description="可选：新售后地址 ID")
    seven_day_return: int | None = Field(default=None, ge=0, le=3, description="可选：七天无理由 1/0")
    listing: int = Field(default=1, ge=0, le=1, description="1=修改后立即提审上架（默认），0=仅存草稿")


class StaffAuditfreeUpdateArgs(BaseModel):
    product_id: str = Field(description="目标在售商品 product_id")
    skus_patch_json: str | None = Field(
        default=None,
        description='可选：SKU 免审调价/改库存 JSON 数组，例：[{"sku_id":"123","sale_price_yuan":45.0,"stock_num":50}]',
    )
    weight_g: int | None = Field(default=None, ge=1, le=500000, description="可选：新毛重（克）")
    express_template_id: str | None = Field(default=None, description="可选：新运费模板 ID")
    after_sale_address_id: str | None = Field(default=None, description="可选：新售后地址 ID")
    seven_day_return: int | None = Field(default=None, ge=0, le=3, description="可选：七天无理由 1/0")
    deliver_method: int | None = Field(default=None, ge=0, le=3, description="可选：发货方式 0/1/3")
    hide_in_window: int | None = Field(default=None, ge=0, le=1, description="可选：橱窗隐藏 0/1")


class StaffDeleteProductArgs(BaseModel):
    product_id: str = Field(description="目标商品 product_id")
    confirm_delete: bool = Field(default=False, description="不可恢复操作确认：仅当管理员明确要求删除商品时传 true")


class StaffUpdateStockArgs(BaseModel):
    product_id: str = Field(description="目标商品 product_id")
    sku_id: str = Field(default="", description="SKU ID（单 SKU 商品可留空自动识别）")
    mode: Literal["add", "sub", "set"] = Field(default="set", description="变更方式：add=增加 | sub=减少 | set=设置为目标库存")
    num: int = Field(ge=0, le=10000000, description="数量（非负整数）")


class StaffStockFlowArgs(BaseModel):
    product_id: str = Field(description="目标商品 product_id")
    sku_id: str = Field(default="", description="SKU ID（单 SKU 商品可留空自动识别）")
    days: int = Field(default=7, ge=1, le=180, description="回溯天数（1~180 天，默认 7）")
    page_size: int = Field(default=20, ge=1, le=50, description="返回条数（默认 20）")


def register_inventory_tools(
    registry: ToolRegistry,
    adapter: ChannelAdapter,
    rag: LocalKnowledgeRAG | None = None,
    margin_guard: MarginGuardrail | None = None,
    storage: Storage | None = None,
) -> None:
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
        if storage is not None and pid:
            records = storage.list_product_audit_records(pid, limit=5)
            detail["audit_history"] = records
            reject_rec = next((r for r in records if int(r.get("status", 0) or 0) in (2, 13, 14, 15, 20) and r.get("reason")), None)
            detail["latest_reject_reason"] = str(reject_rec.get("reason") or "") if reject_rec else ""
        return detail

    async def handle_staff_diagnose_audit_failure(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        return await build_product_audit_diagnosis(adapter, storage, pid)

    async def handle_staff_list_product(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        res = await adapter.list_product(pid)
        res["action"] = "listing"
        res["reason"] = str(args.get("reason") or "")
        if res.get("ok") and rag is not None:
            detail = await adapter.get_product_detail(pid, data_type=3)
            if detail:
                res["rag_sync"] = await sync_product_to_rag(rag, detail)
        return res

    async def handle_staff_delist_product(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        res = await adapter.delist_product(pid)
        res["action"] = "delisting"
        res["reason"] = str(args.get("reason") or "")
        if res.get("ok") and rag is not None:
            res["rag_sync"] = await remove_product_from_rag(rag, pid)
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
        rule["available_templates"] = defaults.get("templates", [])
        rule["available_addresses"] = defaults.get("addresses", [])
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
        title = str(args.get("title") or "").strip()
        short_title = str(args.get("short_title") or "").strip()
        desc_text = str(args.get("desc_text") or "").strip()
        aftersale_desc = str(args.get("aftersale_desc") or "").strip()

        report = ProductComplianceChecker.check_product(
            title=title,
            short_title=short_title,
            desc_text=desc_text,
            aftersale_desc=aftersale_desc,
            attrs=attrs_payload,
            skus=skus_payload,
            require_title=True,
        )
        if report.blocked:
            return {
                "ok": False,
                "compliance_blocked": True,
                "issues": report.to_dict()["issues"],
                "errmsg": "发品前合规质检未通过，请按 issues[].suggestion 修改违规词或问题字段后重试",
            }

        express_info: dict[str, Any] = {"weight": int(args.get("weight_g", 200) or 200)}
        if args.get("express_template_id"):
            express_info["template_id"] = str(args["express_template_id"]).strip()

        listing_val = int(args.get("listing", 1))
        payload: dict[str, Any] = {
            "title": title[:60],
            "short_title": short_title[:20],
            "cats": [{"cat_id": cat_id}],
            "head_imgs": head_imgs[:9],
            "desc_info": {
                "imgs": desc_imgs[:20],
                "desc": desc_text,
            },
            "attrs": attrs_payload,
            "skus": skus_payload,
            "express_info": express_info,
            "aftersale_desc": aftersale_desc,
            "brand_id": str(args.get("brand_id") or "2100000000").strip(),
            "deliver_method": int(args.get("deliver_method", 0) or 0),
            "extra_service": {"seven_day_return": int(args.get("seven_day_return", 1))},
            "listing": listing_val,
        }
        if args.get("after_sale_address_id"):
            payload["after_sale_info"] = {"after_sale_address_id": str(args["after_sale_address_id"]).strip()}

        res = await adapter.create_product(payload)
        if res.get("ok"):
            warns = [i.to_dict() for i in report.issues if i.severity == "WARN"]
            if warns:
                res["compliance_warnings"] = warns
            pid = str(res.get("product_id") or "")
            if pid and listing_val == 1 and rag is not None:
                detail = await adapter.get_product_detail(pid, data_type=3)
                if not detail:
                    detail = {
                        "product_id": pid,
                        "name": title[:60],
                        "status": 5,
                        "sale_status": "在售",
                        "price_yuan": round(min(s["sale_price"] for s in skus_payload) / 100.0, 2),
                        "attrs": {a["attr_key"]: a["attr_value"] for a in attrs_payload},
                        "skus": [
                            {
                                "spec": " / ".join(a["attr_value"] for a in s.get("sku_attrs") or []),
                                "price": round(s["sale_price"] / 100.0, 2),
                                "stock_num": s["stock_num"],
                            }
                            for s in skus_payload
                        ],
                        "aftersale_desc": aftersale_desc,
                    }
                res["rag_sync"] = await sync_product_to_rag(rag, detail)
        return res

    async def handle_staff_check_compliance(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        attrs_val: Any = {}
        raw_attrs = args.get("attrs_json")
        if isinstance(raw_attrs, str) and raw_attrs.strip():
            try:
                attrs_val = json.loads(raw_attrs)
            except Exception:
                attrs_val = {}
        skus_val: Any = []
        raw_skus = args.get("skus_json")
        if isinstance(raw_skus, str) and raw_skus.strip():
            try:
                skus_val = json.loads(raw_skus)
            except Exception:
                skus_val = []
        report = ProductComplianceChecker.check_product(
            title=str(args.get("title") or ""),
            short_title=str(args.get("short_title") or ""),
            desc_text=str(args.get("desc_text") or ""),
            aftersale_desc=str(args.get("aftersale_desc") or ""),
            attrs=attrs_val,
            skus=skus_val if isinstance(skus_val, list) else [],
            require_title=False,
        )
        return report.to_dict()

    async def handle_staff_update_product(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        patch: dict[str, Any] = {}
        for key in ("title", "short_title", "desc_text", "aftersale_desc", "weight_g", "express_template_id", "after_sale_address_id", "seven_day_return"):
            if args.get(key) is not None:
                patch[key] = args[key]

        attrs_for_check: Any = None
        if args.get("attrs_json") is not None:
            try:
                attrs_parsed = json.loads(str(args["attrs_json"]) or "{}")
            except Exception as exc:
                return {"ok": False, "errmsg": f"attrs_json 不是合法 JSON：{exc}"}
            patch["attrs"] = attrs_parsed
            attrs_for_check = attrs_parsed

        skus_for_check: list[dict[str, Any]] | None = None
        if args.get("skus_patch_json") is not None:
            try:
                skus_parsed = json.loads(str(args["skus_patch_json"]) or "[]")
            except Exception as exc:
                return {"ok": False, "errmsg": f"skus_patch_json 不是合法 JSON：{exc}"}
            if not isinstance(skus_parsed, list):
                return {"ok": False, "errmsg": "skus_patch_json 必须是 JSON 数组"}
            patch["skus_patch"] = skus_parsed
            skus_for_check = skus_parsed

        report = ProductComplianceChecker.check_product(
            title=str(patch.get("title") or ""),
            short_title=str(patch.get("short_title") or ""),
            desc_text=str(patch.get("desc_text") or ""),
            aftersale_desc=str(patch.get("aftersale_desc") or ""),
            attrs=attrs_for_check,
            skus=skus_for_check,
            require_title=False,
        )
        if report.blocked:
            return {
                "ok": False,
                "compliance_blocked": True,
                "issues": report.to_dict()["issues"],
                "errmsg": "改品前合规质检未通过，请按 issues[].suggestion 修改后重试",
            }

        if margin_guard is not None and skus_for_check:
            mres = margin_guard.check_skus_patch(pid, skus_for_check)
            if mres.get("blocked"):
                return {"ok": False, "margin_blocked": True, **mres}

        listing_val = int(args.get("listing", 1))
        res = await adapter.update_product(pid, patch, listing=listing_val)
        if res.get("ok"):
            if storage is not None:
                storage.mark_product_audit_remediated(pid)
            warns = [i.to_dict() for i in report.issues if i.severity == "WARN"]
            if warns:
                res["compliance_warnings"] = warns
            if rag is not None:
                detail = await adapter.get_product_detail(pid, data_type=3)
                if detail:
                    res["rag_sync"] = await sync_product_to_rag(rag, detail)
        return res

    async def handle_staff_auditfree_update_product(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        patch: dict[str, Any] = {}
        for key in ("weight_g", "express_template_id", "after_sale_address_id", "seven_day_return", "deliver_method", "hide_in_window"):
            if args.get(key) is not None:
                patch[key] = args[key]
        if args.get("skus_patch_json") is not None:
            try:
                skus_parsed = json.loads(str(args["skus_patch_json"]) or "[]")
            except Exception as exc:
                return {"ok": False, "errmsg": f"skus_patch_json 不是合法 JSON：{exc}"}
            if not isinstance(skus_parsed, list):
                return {"ok": False, "errmsg": "skus_patch_json 必须是 JSON 数组"}
            patch["skus_patch"] = skus_parsed
            if margin_guard is not None:
                mres = margin_guard.check_skus_patch(pid, skus_parsed)
                if mres.get("blocked"):
                    return {"ok": False, "margin_blocked": True, **mres}
        res = await adapter.update_product_auditfree(pid, patch)
        if res.get("ok") and rag is not None:
            detail = await adapter.get_product_detail(pid, data_type=3)
            if detail:
                res["rag_sync"] = await sync_product_to_rag(rag, detail)
        return res

    async def handle_staff_cancel_product_audit(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        return await adapter.cancel_product_audit(pid)

    async def handle_staff_delete_product(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        if not bool(args.get("confirm_delete", False)):
            return {
                "ok": False,
                "errmsg": "删除商品不可恢复，请确认管理员已明确要求删除并将 confirm_delete 设为 true",
            }
        pid = str(args.get("product_id") or "").strip()
        res = await adapter.delete_product(pid)
        if res.get("ok") and rag is not None:
            res["rag_sync"] = await remove_product_from_rag(rag, pid)
        return res

    async def handle_staff_update_stock(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        sid = str(args.get("sku_id") or "").strip()
        mode = str(args.get("mode") or "set").strip().lower()
        diff_map = {"add": 1, "sub": 2, "set": 3}
        if mode not in diff_map:
            return {"ok": False, "errmsg": "mode 仅支持 add / sub / set"}
        num = int(args.get("num", 0))
        res = await adapter.update_product_stock(pid, sid, diff_map[mode], num)
        if res.get("ok") and rag is not None:
            detail = await adapter.get_product_detail(pid, data_type=3)
            if detail:
                res["rag_sync"] = await sync_product_to_rag(rag, detail)
        return res

    async def handle_staff_get_stock_flow(args: dict[str, Any], ctx: BuyerRuntimeContext) -> Any:
        pid = str(args.get("product_id") or "").strip()
        sid = str(args.get("sku_id") or "").strip()
        days = int(args.get("days", 7) or 7)
        page_size = int(args.get("page_size", 20) or 20)
        return await adapter.get_product_stock_flow(pid, sid, days=days, page_size=page_size)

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
            description="[商家专属] 查询指定商品的线上+草稿完整详情（含 status、edit_status、属性、SKU、运费模板及本地审核驳回台账）。",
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
            name="staff_diagnose_audit_failure",
            description="[商家专属] 综合诊断商品审核失败或经营受限原因（融合本地审核回调台账、微信受限场景、类目错放检测、发品前校验与合规雷区扫描，输出可执行整改建议）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=StaffProductIdArgs,
            handler=handle_staff_diagnose_audit_failure,
            allowed_roles=("staff", "admin"),
            enabled=True,
            timeout_s=25.0,
            tags=("inventory", "staff_only", "merchant_ops", "audit"),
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
            description="[商家专属] 新建并发布商品（自动合规质检、补齐默认运费模板/售后地址/无品牌ID，自动同步客服知识库；主图留空自动使用暂存图；默认 listing=1 立即提审上架）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=StaffCreateProductArgs,
            handler=handle_staff_create_product,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=True,
            timeout_s=20.0,
            max_arg_str_len=6000,
            tags=("inventory", "write", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_check_product_compliance",
            description="[商家专属] 发品/改品前广告法与微信小店违禁词合规预检（纯规则秒级检测，不写库）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=StaffComplianceCheckArgs,
            handler=handle_staff_check_compliance,
            allowed_roles=("staff", "admin"),
            enabled=True,
            max_arg_str_len=6000,
            tags=("inventory", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_update_product",
            description="[商家专属] 全量深合并修改商品（支持修改标题/短标题/详情/属性/SKU/运费/售后地址，自动保留未改动SKU与必填属性，自动合规质检并同步RAG）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=StaffUpdateProductArgs,
            handler=handle_staff_update_product,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=True,
            timeout_s=25.0,
            max_arg_str_len=6000,
            tags=("inventory", "write", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_auditfree_update_product",
            description="[商家专属] 在售商品免审即时更新（改价/改库存/换运费模板/换售后地址/改七天无理由立即生效，无需审核）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=StaffAuditfreeUpdateArgs,
            handler=handle_staff_auditfree_update_product,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=True,
            timeout_s=20.0,
            max_arg_str_len=6000,
            tags=("inventory", "write", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_cancel_product_audit",
            description="[商家专属] 撤回处于审核中（edit_status=2）的商品审核申请。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=StaffProductIdArgs,
            handler=handle_staff_cancel_product_audit,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=True,
            timeout_s=15.0,
            tags=("inventory", "write", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_delete_product",
            description="[商家专属] 永久删除商品（高危不可恢复，需管理员明确指示删除且传 confirm_delete=true）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=StaffDeleteProductArgs,
            handler=handle_staff_delete_product,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=True,
            timeout_s=15.0,
            tags=("inventory", "write", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_update_stock",
            description="[商家专属] 实时增减或设置指定 SKU 库存（单 SKU 商品可省略 sku_id 自动识别，自动同步客服知识库）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L2_WRITE_AUTO,
            args_schema=StaffUpdateStockArgs,
            handler=handle_staff_update_stock,
            allowed_roles=("staff", "admin"),
            idempotent=True,
            enabled=True,
            timeout_s=15.0,
            tags=("inventory", "write", "staff_only", "merchant_ops"),
        )
    )

    registry.register(
        ToolSpec(
            name="staff_get_stock_flow",
            description="[商家专属] 查询指定 SKU 的库存变动流水记录（支持回溯 1~180 天，含下单扣除/取消释放/手工改库）。",
            domain=ToolDomain.INVENTORY,
            permission=PermissionLevel.L0_READ_PUBLIC,
            args_schema=StaffStockFlowArgs,
            handler=handle_staff_get_stock_flow,
            allowed_roles=("staff", "admin"),
            enabled=True,
            timeout_s=15.0,
            tags=("inventory", "staff_only", "merchant_ops"),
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
