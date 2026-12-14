import hashlib
import time
from typing import Any

from src.channels.base import ChannelAdapter


class MockShopAdapter(ChannelAdapter):
    """
    本地 Mock 电商店铺适配器。
    与真实微信小店实现完全一致的 ChannelAdapter 接口，支持买家客服与商家商品上下架/发品全流程联调。
    """

    def __init__(self) -> None:
        self._products: dict[str, dict[str, Any]] = {
            "P001": {
                "product_id": "P001",
                "name": "重磅 280g 纯棉短袖 T 恤",
                "price": 89.0,
                "price_yuan": 89.0,
                "status": 5,
                "sale_status": "在售",
                "edit_status": 4,
                "edit_status_text": "审核通过",
                "fabric": "100% 新疆精梳棉，不易变形不起球",
                "stock": {"S": 12, "M": 5, "L": 0, "XL": 8},
                "total_stock": 25,
                "restock_note": "L 码预计 3 天后补货",
                "head_imgs": [
                    "https://mmecimage.cn/p/mock/p001_1",
                    "https://mmecimage.cn/p/mock/p001_2",
                    "https://mmecimage.cn/p/mock/p001_3",
                ],
                "attrs": {"产地": "中国大陆", "材质": "纯棉"},
                "skus": [
                    {"sku_id": "S001", "spec": "S", "price": 89.0, "stock_num": 12},
                    {"sku_id": "S002", "spec": "M", "price": 89.0, "stock_num": 5},
                    {"sku_id": "S003", "spec": "L", "price": 89.0, "stock_num": 0},
                    {"sku_id": "S004", "spec": "XL", "price": 89.0, "stock_num": 8},
                ],
            },
            "P002": {
                "product_id": "P002",
                "name": "UPF50+ 冰丝防晒外套",
                "price": 159.0,
                "price_yuan": 159.0,
                "status": 5,
                "sale_status": "在售",
                "edit_status": 4,
                "edit_status_text": "审核通过",
                "fabric": "凉感冰丝锦纶，透气防紫外线",
                "stock": {"M": 20, "L": 15, "XL": 9},
                "total_stock": 44,
                "restock_note": "现货充足，16:00 前下单当天发",
                "head_imgs": [
                    "https://mmecimage.cn/p/mock/p002_1",
                    "https://mmecimage.cn/p/mock/p002_2",
                    "https://mmecimage.cn/p/mock/p002_3",
                ],
                "attrs": {"产地": "中国大陆", "材质": "冰丝锦纶"},
                "skus": [
                    {"sku_id": "S005", "spec": "M", "price": 159.0, "stock_num": 20},
                    {"sku_id": "S006", "spec": "L", "price": 159.0, "stock_num": 15},
                    {"sku_id": "S007", "spec": "XL", "price": 159.0, "stock_num": 9},
                ],
            },
        }
        self._next_product_seq = 1003
        self._stock_flows: dict[str, list[dict[str, Any]]] = {}

        self._mock_categories: list[dict[str, Any]] = [
            {
                "cat_id": "1961",
                "name": "数据线",
                "full_path": "手机通讯 > 手机配件 > 数据线",
                "cats": [{"cat_id": "1941"}, {"cat_id": "1949"}, {"cat_id": "1961"}],
            },
            {
                "cat_id": "1965",
                "name": "蓝牙耳机",
                "full_path": "手机通讯 > 手机配件 > 蓝牙耳机",
                "cats": [{"cat_id": "1941"}, {"cat_id": "1949"}, {"cat_id": "1965"}],
            },
            {
                "cat_id": "1955",
                "name": "手机支架",
                "full_path": "手机通讯 > 手机配件 > 手机支架",
                "cats": [{"cat_id": "1941"}, {"cat_id": "1949"}, {"cat_id": "1955"}],
            },
            {
                "cat_id": "1455",
                "name": "其它清洁用品",
                "full_path": "家庭清洁/纸品 > 家庭环境清洁 > 其它清洁用品",
                "cats": [{"cat_id": "1453"}, {"cat_id": "1454"}, {"cat_id": "1455"}],
            },
        ]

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
        return {"errcode": 0, "errmsg": "ok (mock)", "touser": buyer_id, "length": len(text)}

    async def list_products(self, status: int | None = 5, page_size: int = 20) -> list[dict[str, Any]]:
        items = list(self._products.values())
        if status is not None:
            items = [p for p in items if int(p.get("status", 5)) == int(status)]
        return items[:page_size]

    async def get_product_stock(self, product_id: str) -> dict[str, Any]:
        return self._products.get(str(product_id), {})

    async def get_product_detail(self, product_id: str, data_type: int = 3) -> dict[str, Any]:
        item = self._products.get(str(product_id))
        if not item:
            return {}
        return dict(item)

    async def list_product(self, product_id: str) -> dict[str, Any]:
        pid = str(product_id)
        item = self._products.get(pid)
        if not item:
            return {"ok": False, "errcode": 10020052, "errmsg": f"商品 {pid} 不存在"}
        if int(item.get("status", 5)) == 5:
            return {"ok": True, "errcode": 0, "already_in_state": True, "product_id": pid, "status": 5, "sale_status": "在售", "message": "商品已在售，无需重复上架"}
        if int(item.get("status", 5)) in (13, 20):
            return {"ok": False, "errcode": 10020053, "errmsg": "商品处于违规下架/封禁状态，无法直接上架"}
        item["status"] = 5
        item["sale_status"] = "在售"
        return {"ok": True, "errcode": 0, "product_id": pid, "name": item.get("name", ""), "status": 5, "sale_status": "在售", "message": "商品已成功上架（Mock）"}

    async def delist_product(self, product_id: str) -> dict[str, Any]:
        pid = str(product_id)
        item = self._products.get(pid)
        if not item:
            return {"ok": False, "errcode": 10020052, "errmsg": f"商品 {pid} 不存在"}
        if int(item.get("status", 5)) == 11:
            return {"ok": True, "errcode": 0, "already_in_state": True, "product_id": pid, "status": 11, "sale_status": "自主下架", "message": "商品已处于自主下架状态"}
        item["status"] = 11
        item["sale_status"] = "自主下架"
        return {"ok": True, "errcode": 0, "product_id": pid, "name": item.get("name", ""), "status": 11, "sale_status": "自主下架", "message": "商品已成功下架（Mock）"}

    async def list_authorized_categories(self, keyword: str = "") -> list[dict[str, Any]]:
        kw = (keyword or "").strip().lower()
        if not kw:
            return list(self._mock_categories)
        return [
            c for c in self._mock_categories
            if kw in c["name"].lower() or kw in c["full_path"].lower() or kw == c["cat_id"]
        ]

    async def get_category_rule(self, cat_id: str) -> dict[str, Any]:
        cid = str(cat_id)
        if cid == "1961":
            return {
                "ok": True,
                "cat_id": "1961",
                "name": "数据线",
                "cats": [{"cat_id": "1941"}, {"cat_id": "1949"}, {"cat_id": "1961"}],
                "deposit_yuan": 1000.0,
                "is_limit_brand": False,
                "seven_day_return": True,
                "required_attrs": [
                    {"name": "长度", "type": "string", "options": []},
                    {"name": "接口/接头", "type": "select_one", "options": ["MicroUSB", "AtoType-c", "Type-C转Lightning", "雷电接口", "Atolightning", "Type-C"]},
                    {"name": "分线接头数", "type": "select_one", "options": ["单头", "一拖二", "一拖三"]},
                    {"name": "型号", "type": "string", "options": []},
                    {"name": "产地", "type": "select_one", "options": ["中国大陆", "中国香港", "国外"]},
                    {"name": "保修期", "type": "string", "options": []},
                ],
                "optional_attrs": [
                    {"name": "包装规格", "type": "select_one", "options": ["单条装", "多条装"]},
                    {"name": "材质", "type": "string", "options": []},
                    {"name": "输入电流", "type": "string", "options": []},
                    {"name": "包装清单", "type": "string", "options": []},
                ],
                "sale_attrs": [],
                "mandatory_quas": [],
            }
        return {
            "ok": True,
            "cat_id": cid,
            "name": f"Mock类目({cid})",
            "cats": [{"cat_id": "1941"}, {"cat_id": "1949"}, {"cat_id": cid}],
            "deposit_yuan": 1000.0,
            "is_limit_brand": False,
            "seven_day_return": True,
            "required_attrs": [{"name": "产地", "type": "select_one", "options": ["中国大陆"]}],
            "optional_attrs": [],
            "sale_attrs": [],
            "mandatory_quas": [],
        }

    async def get_default_logistics_and_address(self) -> dict[str, Any]:
        return {
            "default_template": {"template_id": "MOCK_TPL_001", "name": "全国包邮(Mock)", "is_default": True},
            "templates": [{"template_id": "MOCK_TPL_001", "name": "全国包邮(Mock)", "is_default": True}],
            "default_address": {"address_id": "MOCK_ADDR_001", "province": "吉林省", "city": "长春市", "default_send": True, "default_recv": True},
            "addresses": [{"address_id": "MOCK_ADDR_001", "province": "吉林省", "city": "长春市", "default_send": True, "default_recv": True}],
        }

    async def upload_product_image(self, image_bytes: bytes, filename: str = "product.png") -> dict[str, Any]:
        if not image_bytes:
            return {"ok": False, "errcode": -1, "errmsg": "图片内容为空"}
        digest = hashlib.sha256(image_bytes).hexdigest()[:12]
        return {
            "ok": True,
            "errcode": 0,
            "img_url": f"https://mmecimage.cn/p/mock/{digest}",
            "media_id": f"mock_media_{digest}",
            "width": 800,
            "height": 800,
            "filename": filename,
        }

    async def create_product(self, payload: dict[str, Any]) -> dict[str, Any]:
        title = str(payload.get("title") or "").strip()
        head_imgs = [u for u in (payload.get("head_imgs") or []) if str(u).strip()]
        skus = payload.get("skus") or []
        if not title:
            return {"ok": False, "errcode": -1, "errmsg": "缺少必填字段 title（商品标题）"}
        if len(head_imgs) < 3:
            return {"ok": False, "errcode": -1, "errmsg": f"微信小店要求至少 3 张主图（当前 {len(head_imgs)} 张）"}
        if not skus:
            return {"ok": False, "errcode": -1, "errmsg": "至少需要配置 1 个 SKU（含售价和库存）"}

        pid = f"P{self._next_product_seq}"
        self._next_product_seq += 1
        listing = int(payload.get("listing", 1))
        min_price_yuan = min(round(int(s.get("sale_price", 0)) / 100.0, 2) for s in skus)
        stock_map: dict[str, int] = {}
        skus_norm: list[dict[str, Any]] = []
        for i, s in enumerate(skus):
            attrs = s.get("sku_attrs") or []
            label = " / ".join(f"{a.get('attr_key', '')}:{a.get('attr_value', '')}".strip(":") for a in attrs if a.get("attr_value")) or f"规格{i + 1}"
            stk = int(s.get("stock_num", 0))
            stock_map[label] = stk
            skus_norm.append({"sku_id": f"{pid}_S{i + 1}", "spec": label, "price": round(int(s.get("sale_price", 0)) / 100.0, 2), "stock_num": stk})

        self._products[pid] = {
            "product_id": pid,
            "name": title,
            "short_title": payload.get("short_title") or title[:20],
            "price": min_price_yuan,
            "price_yuan": min_price_yuan,
            "status": 5 if listing == 1 else 0,
            "sale_status": "在售" if listing == 1 else "草稿/待上架",
            "edit_status": 4 if listing == 1 else 1,
            "edit_status_text": "审核通过" if listing == 1 else "编辑中",
            "head_imgs": head_imgs,
            "desc_info": payload.get("desc_info") or {},
            "cats": payload.get("cats") or [],
            "attrs": {a.get("attr_key", ""): a.get("attr_value", "") for a in (payload.get("attrs") or []) if a.get("attr_key")},
            "stock": stock_map,
            "total_stock": sum(stock_map.values()),
            "skus": skus_norm,
        }
        return {
            "ok": True,
            "errcode": 0,
            "product_id": pid,
            "create_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "listing": listing,
            "title": title,
            "status": self._products[pid]["status"],
            "sale_status": self._products[pid]["sale_status"],
            "message": "商品已创建并上架（Mock）" if listing == 1 else "商品草稿已创建（Mock）",
        }

    def _sync_mock_product_totals(self, item: dict[str, Any]) -> None:
        skus = item.get("skus") or []
        stock_map: dict[str, int] = {}
        prices: list[float] = []
        for s in skus:
            spec = str(s.get("spec") or s.get("sku_id") or "默认")
            stock_map[spec] = int(s.get("stock_num", 0) or 0)
            p = float(s.get("price", 0) or 0)
            if p > 0:
                prices.append(p)
        item["stock"] = stock_map
        item["total_stock"] = sum(stock_map.values())
        if prices:
            min_p = round(min(prices), 2)
            item["price"] = min_p
            item["price_yuan"] = min_p

    async def update_product(self, product_id: str, patch: dict[str, Any], *, listing: int = 1) -> dict[str, Any]:
        pid = str(product_id).strip()
        item = self._products.get(pid)
        if not item:
            return {"ok": False, "errcode": 10020052, "errmsg": f"商品 {pid} 不存在"}
        if int(item.get("edit_status", 4)) == 2:
            return {"ok": False, "errcode": 10020047, "errmsg": "商品正在审核中，请先撤回审核后再修改"}
        p = dict(patch or {})
        if p.get("title"):
            item["name"] = str(p["title"]).strip()[:60]
        if "short_title" in p and p["short_title"] is not None:
            item["short_title"] = str(p["short_title"]).strip()[:20]
        if "aftersale_desc" in p and p["aftersale_desc"] is not None:
            item["aftersale_desc"] = str(p["aftersale_desc"]).strip()
        if p.get("desc_text") is not None:
            desc_info = dict(item.get("desc_info") or {})
            desc_info["desc"] = str(p["desc_text"]).strip()
            item["desc_info"] = desc_info
        if isinstance(p.get("head_imgs"), list) and len(p["head_imgs"]) >= 3:
            item["head_imgs"] = list(p["head_imgs"])[:9]
        if p.get("attrs") is not None:
            attrs = dict(item.get("attrs") or {})
            raw_a = p["attrs"]
            if isinstance(raw_a, dict):
                for k, v in raw_a.items():
                    if str(k).strip() and str(v).strip():
                        attrs[str(k).strip()] = str(v).strip()
            elif isinstance(raw_a, list):
                for a in raw_a:
                    if isinstance(a, dict) and a.get("attr_key") and a.get("attr_value"):
                        attrs[str(a["attr_key"]).strip()] = str(a["attr_value"]).strip()
            item["attrs"] = attrs
        if p.get("express_template_id") or p.get("weight_g") is not None:
            exp = dict(item.get("express_info") or {})
            if p.get("express_template_id"):
                exp["template_id"] = str(p["express_template_id"]).strip()
            if p.get("weight_g") is not None:
                exp["weight"] = int(p["weight_g"])
            item["express_info"] = exp
        if p.get("after_sale_address_id"):
            item["after_sale_info"] = {"after_sale_address_id": str(p["after_sale_address_id"]).strip()}
        if p.get("seven_day_return") is not None:
            item["extra_service"] = {"seven_day_return": int(p["seven_day_return"])}

        if isinstance(p.get("skus_patch"), list) and p["skus_patch"]:
            cur_skus = list(item.get("skus") or [])
            for sp in p["skus_patch"]:
                if not isinstance(sp, dict):
                    continue
                target_sid = str(sp.get("sku_id") or "").strip()
                target_spec = str(sp.get("spec_value") or sp.get("spec") or "").strip()
                matched = None
                for cs in cur_skus:
                    if target_sid and str(cs.get("sku_id") or "") == target_sid:
                        matched = cs
                        break
                    if target_spec and target_spec in str(cs.get("spec") or ""):
                        matched = cs
                        break
                if matched is None and len(cur_skus) == 1 and len(p["skus_patch"]) == 1 and not target_sid:
                    matched = cur_skus[0]
                if matched is not None:
                    if sp.get("sale_price_yuan") is not None:
                        matched["price"] = round(float(sp["sale_price_yuan"]), 2)
                    elif sp.get("sale_price") is not None:
                        matched["price"] = round(int(sp["sale_price"]) / 100.0, 2)
                    if sp.get("stock_num") is not None:
                        matched["stock_num"] = int(sp["stock_num"])
                else:
                    price_y = (
                        round(float(sp["sale_price_yuan"]), 2)
                        if sp.get("sale_price_yuan") is not None
                        else round(int(sp.get("sale_price") or 0) / 100.0, 2)
                    )
                    if price_y > 0:
                        cur_skus.append(
                            {
                                "sku_id": f"{pid}_S{len(cur_skus) + 1}",
                                "spec": target_spec or f"规格{len(cur_skus) + 1}",
                                "price": price_y,
                                "stock_num": int(sp.get("stock_num", 0)),
                            }
                        )
            item["skus"] = cur_skus
        self._sync_mock_product_totals(item)
        item["status"] = 5 if int(listing) == 1 else item.get("status", 0)
        item["sale_status"] = "在售" if int(listing) == 1 else item.get("sale_status", "草稿/待上架")
        item["edit_status"] = 4 if int(listing) == 1 else 1
        item["edit_status_text"] = "审核通过" if int(listing) == 1 else "编辑中"
        return {
            "ok": True,
            "errcode": 0,
            "product_id": pid,
            "update_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "listing": int(listing),
            "title": item["name"],
            "message": f"商品「{item['name']}」已更新（Mock）",
        }

    async def update_product_auditfree(self, product_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        pid = str(product_id).strip()
        item = self._products.get(pid)
        if not item:
            return {"ok": False, "errcode": 10020052, "errmsg": f"商品 {pid} 不存在"}
        if int(item.get("status", 0)) != 5:
            return {"ok": False, "errcode": 10020065, "errmsg": "免审更新仅支持在售商品"}
        if int(item.get("edit_status", 4)) == 2:
            return {"ok": False, "errcode": 10020047, "errmsg": "商品正在审核中"}
        p = dict(patch or {})
        supported = {"skus_patch", "weight_g", "express_template_id", "after_sale_address_id", "seven_day_return", "deliver_method", "hide_in_window"}
        if any(k in p for k in ("title", "short_title", "desc_text", "attrs", "head_imgs")) and not any(p.get(k) is not None for k in supported):
            return {"ok": False, "errcode": -1, "errmsg": "免审更新不支持修改标题/主图/详情/属性"}
        if isinstance(p.get("skus_patch"), list):
            cur_skus = list(item.get("skus") or [])
            for sp in p["skus_patch"]:
                if not isinstance(sp, dict):
                    continue
                target_sid = str(sp.get("sku_id") or "").strip()
                target_spec = str(sp.get("spec_value") or sp.get("spec") or "").strip()
                matched = None
                for cs in cur_skus:
                    if target_sid and str(cs.get("sku_id") or "") == target_sid:
                        matched = cs
                        break
                    if target_spec and target_spec in str(cs.get("spec") or ""):
                        matched = cs
                        break
                if matched is None and len(cur_skus) == 1 and len(p["skus_patch"]) == 1 and not target_sid:
                    matched = cur_skus[0]
                if matched is None:
                    return {"ok": False, "errcode": -1, "errmsg": "未匹配到线上 SKU"}
                if sp.get("sale_price_yuan") is not None:
                    matched["price"] = round(float(sp["sale_price_yuan"]), 2)
                elif sp.get("sale_price") is not None:
                    matched["price"] = round(int(sp["sale_price"]) / 100.0, 2)
                if sp.get("stock_num") is not None:
                    matched["stock_num"] = int(sp["stock_num"])
        self._sync_mock_product_totals(item)
        return {"ok": True, "errcode": 0, "product_id": pid, "mode": "auditfree", "title": item["name"], "message": f"商品「{item['name']}」已完成免审即时更新（Mock）"}

    async def cancel_product_audit(self, product_id: str) -> dict[str, Any]:
        pid = str(product_id).strip()
        item = self._products.get(pid)
        if not item:
            return {"ok": False, "errcode": 10020052, "errmsg": f"商品 {pid} 不存在"}
        if int(item.get("edit_status", 0)) != 2:
            return {"ok": False, "errcode": 10020044, "errmsg": "商品当前未处于审核中"}
        item["edit_status"] = 1
        item["edit_status_text"] = "编辑中"
        return {"ok": True, "errcode": 0, "product_id": pid, "edit_status": 1, "edit_status_text": "编辑中", "message": f"商品「{item['name']}」已撤回审核（Mock）"}

    async def delete_product(self, product_id: str) -> dict[str, Any]:
        pid = str(product_id).strip()
        item = self._products.get(pid)
        if not item:
            return {"ok": False, "errcode": 10020052, "errmsg": f"商品 {pid} 不存在"}
        if int(item.get("edit_status", 0)) == 2:
            return {"ok": False, "errcode": 10020049, "errmsg": "商品正在审核中不可直接删除"}
        self._products.pop(pid, None)
        return {"ok": True, "errcode": 0, "product_id": pid, "name": item.get("name", ""), "status": 9, "message": f"商品「{item.get('name') or pid}」已删除（Mock）"}

    async def update_product_stock(self, product_id: str, sku_id: str, diff_type: int, num: int) -> dict[str, Any]:
        pid = str(product_id).strip()
        item = self._products.get(pid)
        if not item:
            return {"ok": False, "errcode": 10020052, "errmsg": f"商品 {pid} 不存在"}
        skus = item.get("skus") or []
        sid = str(sku_id or "").strip()
        target = None
        if not sid and len(skus) == 1:
            target = skus[0]
            sid = str(target["sku_id"])
        else:
            for s in skus:
                if str(s.get("sku_id") or "") == sid:
                    target = s
                    break
        if target is None:
            return {"ok": False, "errcode": -1, "errmsg": "请指定有效 sku_id" if len(skus) > 1 else "未找到目标 SKU", "skus": skus}

        dt = int(diff_type)
        qty = int(num)
        if dt not in (1, 2, 3) or qty < 0:
            return {"ok": False, "errcode": -1, "errmsg": "diff_type 仅支持 1/2/3 且 num>=0"}
        before = int(target.get("stock_num", 0))
        if dt == 1:
            after = before + qty
        elif dt == 2:
            after = max(0, before - qty)
        else:
            after = qty
        target["stock_num"] = after
        self._sync_mock_product_totals(item)

        flow_key = f"{pid}:{sid}"
        op_map = {1: (2, "增加库存"), 2: (3, "减少库存"), 3: (0, "设置库存")}
        op_code, op_text = op_map[dt]
        now_ts = int(time.time())
        self._stock_flows.setdefault(flow_key, []).insert(
            0,
            {
                "op_type": op_code,
                "op_text": op_text,
                "amount": qty,
                "beginning_amount": before,
                "ending_amount": after,
                "update_time": now_ts,
                "time_text": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now_ts)),
                "order_id": "",
            },
        )
        return {"ok": True, "errcode": 0, "product_id": pid, "sku_id": sid, "diff_type": dt, "num": qty, "ending_stock": after, "message": f"SKU {sid} 库存已更新为 {after}（Mock）"}

    async def get_product_stock_flow(
        self, product_id: str, sku_id: str = "", *, days: int = 7, page_size: int = 20
    ) -> dict[str, Any]:
        pid = str(product_id).strip()
        item = self._products.get(pid)
        if not item:
            return {"ok": False, "errcode": 10020052, "errmsg": f"商品 {pid} 不存在", "flows": []}
        skus = item.get("skus") or []
        sid = str(sku_id or "").strip()
        if not sid and len(skus) == 1:
            sid = str(skus[0]["sku_id"])
        if not sid:
            return {"ok": False, "errcode": -1, "errmsg": "该商品包含多个 SKU，请指定 sku_id", "skus": skus, "flows": []}
        flows = list(self._stock_flows.get(f"{pid}:{sid}", []))[:page_size]
        return {"ok": True, "errcode": 0, "product_id": pid, "sku_id": sid, "days": days, "count": len(flows), "flows": flows}

    async def list_orders(self, buyer_id: str) -> list[dict[str, Any]]:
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
