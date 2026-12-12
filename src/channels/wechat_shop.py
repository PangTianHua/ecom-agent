import asyncio
import struct
import time
import uuid
from typing import Any

import httpx

from src.channels.base import ChannelAdapter


class WeChatShopError(RuntimeError):
    """微信小店 OpenAPI 调用异常"""


def _detect_image_meta(image_bytes: bytes, filename: str = "product.png") -> tuple[int, int, str]:
    """零依赖解析 PNG / JPEG / WebP 图片尺寸与 MIME 类型"""
    if len(image_bytes) >= 24 and image_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", image_bytes[16:24])
        return max(1, w), max(1, h), "image/png"
    if len(image_bytes) >= 30 and image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        chunk = image_bytes[12:16]
        if chunk == b"VP8X" and len(image_bytes) >= 30:
            w = 1 + int.from_bytes(image_bytes[24:27], "little")
            h = 1 + int.from_bytes(image_bytes[27:30], "little")
            return max(1, w), max(1, h), "image/webp"
        return 800, 800, "image/webp"
    if len(image_bytes) >= 4 and image_bytes[:2] == b"\xff\xd8":
        i = 2
        n = len(image_bytes)
        while i + 9 < n:
            if image_bytes[i] != 0xFF:
                i += 1
                continue
            marker = image_bytes[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", image_bytes[i + 5 : i + 9])
                return max(1, w), max(1, h), "image/jpeg"
            if i + 4 > n:
                break
            seg_len = struct.unpack(">H", image_bytes[i + 2 : i + 4])[0]
            if seg_len < 2:
                break
            i += 2 + seg_len
        return 800, 800, "image/jpeg"
    lower = (filename or "").lower()
    mime = "image/jpeg" if lower.endswith((".jpg", ".jpeg")) else "image/png"
    return 800, 800, mime


class WeChatShopAdapter(ChannelAdapter):
    """
    真实微信小店 OpenAPI 适配器：
    - 使用官方推荐的 stable_token（自动缓存与提前续期，避免多处刷新冲突）
    - 封装客服发消息、商品上下架/新建发布、图片上传、类目规则、运费模板、订单与售后接口
    """

    BASE_URL = "https://api.weixin.qq.com"

    PRODUCT_STATUS_MAP: dict[int, str] = {
        0: "草稿/初始",
        5: "在售",
        6: "回收站",
        9: "已删除",
        11: "自主下架",
        12: "售罄下架",
        13: "违规下架",
        14: "保证金不足下架",
        15: "品牌过期下架",
        20: "商品封禁",
    }

    EDIT_STATUS_MAP: dict[int, str] = {
        0: "初始",
        1: "编辑中",
        2: "审核中",
        3: "审核失败",
        4: "审核通过",
        7: "上传中",
        8: "上传失败",
    }

    PRODUCT_ERROR_HINTS: dict[int, str] = {
        48001: "当前自研应用缺少该接口权限，请在微信小店后台「服务市场-经营工具-自研」检查接口权限",
        10020038: "商品缺少有效 SKU 信息（需至少 1 个 SKU，含售价与库存）",
        10020047: "商品正在审核中，请等待审核完成后再操作",
        10020049: "商品草稿正在审核中，暂不可重复提交",
        10020050: "无权操作该商品或缺少商品管理写权限",
        10020052: "商品不存在，请核对 product_id",
        10020053: "商品处于违规下架或封禁状态，需在微信小店后台申诉处理",
        10020061: "图片 URL 非法或未上传至微信小店图床（需 mmecimage.cn 永久链接）",
        10020065: "商品当前未处于在售状态，无法下架",
        10020067: "商品图片/资料正在上传处理中，请稍后重试",
        10020068: "运费模板为按重量计费时，必须填写大于 0 的商品重量（克）",
        10020070: "店铺类目保证金不足，请在微信小店后台补足保证金或更换低保证金类目",
        10020108: "该类目强制要求支持七天无理由退货（seven_day_return 需设为 1）",
        10020216: "缺少类目必填的销售属性（sku_attrs）",
    }

    def __init__(self, app_id: str, app_secret: str) -> None:
        self.app_id = app_id
        self.app_secret = app_secret
        self._access_token: str = ""
        self._expires_at: float = 0.0
        self._token_lock = asyncio.Lock()
        self._http_client: httpx.AsyncClient | None = None
        # 45 秒商品与库存短时缓存，避免同轮/高频咨询反复触发 1-2s 远程拉取
        self._products_cache: tuple[float, list[dict[str, Any]]] | None = None
        self._stock_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        # 10 分钟类目与运费模板/地址缓存
        self._auth_cats_cache: tuple[float, list[dict[str, Any]]] | None = None
        self._logistics_cache: tuple[float, dict[str, Any]] | None = None

    def _invalidate_product_caches(self, product_id: str | None = None) -> None:
        self._products_cache = None
        if product_id:
            self._stock_cache.pop(str(product_id), None)
        else:
            self._stock_cache.clear()

    @classmethod
    def _explain_product_error(cls, errcode: int, errmsg: str) -> str:
        hint = cls.PRODUCT_ERROR_HINTS.get(int(errcode or 0))
        if hint:
            return f"{hint}（errcode={errcode}, errmsg={errmsg}）"
        return f"微信小店返回错误：errcode={errcode}, errmsg={errmsg}"

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(timeout=12.0)
        return self._http_client

    @property
    def mode_name(self) -> str:
        return "wechat_live"

    async def get_access_token(self, force_refresh: bool = False) -> str:
        async with self._token_lock:
            if not force_refresh and self._access_token and time.time() < self._expires_at - 120:
                return self._access_token

            client = self._get_client()
            resp = await client.post(
                f"{self.BASE_URL}/cgi-bin/stable_token",
                json={
                    "grant_type": "client_credential",
                    "appid": self.app_id,
                    "secret": self.app_secret,
                    "force_refresh": force_refresh,
                },
            )
            resp.raise_for_status()
            data = resp.json()

            if "access_token" not in data:
                raise WeChatShopError(f"获取 stable_token 失败: {data}")

            self._access_token = data["access_token"]
            self._expires_at = time.time() + int(data.get("expires_in", 7200))
            return self._access_token

    async def _post_api_raw(self, path: str, payload: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        token = await self.get_access_token()
        url = f"{self.BASE_URL}{path}"
        client = self._get_client()
        kwargs: dict[str, Any] = {"params": {"access_token": token}, "json": payload}
        if timeout is not None:
            kwargs["timeout"] = timeout
        resp = await client.post(url, **kwargs)
        resp.raise_for_status()
        data = resp.json()

        # Token 失效码（40001 / 42001）自动刷新重试一次
        if data.get("errcode") in (40001, 42001):
            token = await self.get_access_token(force_refresh=True)
            kwargs["params"] = {"access_token": token}
            resp = await client.post(url, **kwargs)
            resp.raise_for_status()
            data = resp.json()
        return data

    async def _post_api(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = await self._post_api_raw(path, payload)
        if data.get("errcode", 0) != 0:
            raise WeChatShopError(f"调用 {path} 失败: errcode={data.get('errcode')}, errmsg={data.get('errmsg')}")
        return data

    async def send_text(self, buyer_id: str, text: str) -> dict[str, Any]:
        """向微信小店买家发送文本消息（超 500 字自动安全分片，遵循 commkf/sendmsg 官方协议）"""
        max_chunk = 500
        chunks: list[str] = []
        remaining = (text or "").strip()
        while len(remaining) > max_chunk:
            cut = remaining.rfind("\n", 0, max_chunk)
            if cut <= 100:
                cut = max_chunk
            chunks.append(remaining[:cut].strip())
            remaining = remaining[cut:].strip()
        if remaining:
            chunks.append(remaining)

        last_res: dict[str, Any] = {"errcode": 0, "errmsg": "ok"}
        for idx, chunk in enumerate(chunks):
            payload = {
                "request_id": str(uuid.uuid4()),
                "open_id": buyer_id,
                "msg_type": "text",
                "text": {"content": chunk},
            }
            last_res = await self._post_api("/channels/ec/commkf/sendmsg", payload)
            if idx < len(chunks) - 1:
                await asyncio.sleep(0.2)
        return last_res

    @staticmethod
    def _format_sku_label(sku: dict[str, Any], index: int) -> str:
        attrs = sku.get("sku_attrs") or []
        parts = [f"{a.get('attr_key', '')}:{a.get('attr_value', '')}".strip(":") for a in attrs if a.get("attr_value")]
        return " / ".join(parts) if parts else f"规格{index + 1}"

    def _normalize_product(self, product: dict[str, Any], live_stocks: dict[str, int] | None = None) -> dict[str, Any]:
        skus_raw = product.get("skus") or []
        stock_map: dict[str, int] = {}
        skus_norm: list[dict[str, Any]] = []
        min_price_cents: int | None = None

        for idx, sku in enumerate(skus_raw):
            sku_id = str(sku.get("sku_id", ""))
            label = self._format_sku_label(sku, idx)
            sale_price = int(sku.get("sale_price", 0) or 0)
            if sale_price > 0 and (min_price_cents is None or sale_price < min_price_cents):
                min_price_cents = sale_price
            stock_num = (
                live_stocks[sku_id]
                if live_stocks and sku_id in live_stocks
                else int(sku.get("stock_num", 0) or 0)
            )
            stock_map[label] = stock_num
            skus_norm.append(
                {
                    "sku_id": sku_id,
                    "spec": label,
                    "price": round(sale_price / 100.0, 2),
                    "stock_num": stock_num,
                }
            )

        if min_price_cents is None:
            min_price_cents = int(product.get("min_price", 0) or 0)

        attrs = {
            a.get("attr_key", ""): a.get("attr_value", "")
            for a in (product.get("attrs") or [])
            if a.get("attr_key") and a.get("attr_value")
        }

        status_code = int(product.get("status", 5) or 0)
        return {
            "product_id": str(product.get("product_id", "")),
            "name": product.get("title", ""),
            "short_title": product.get("short_title", ""),
            "status": status_code,
            "sale_status": self.PRODUCT_STATUS_MAP.get(status_code, f"状态码:{status_code}"),
            "price_yuan": round(min_price_cents / 100.0, 2),
            "price": round(min_price_cents / 100.0, 2),
            "attrs": attrs,
            "stock": stock_map,
            "total_stock": sum(stock_map.values()),
            "skus": skus_norm,
            "head_imgs": list(product.get("head_imgs") or []),
            "cats": list(product.get("cats") or []),
            "express_info": product.get("express_info") or {},
        }

    async def list_products(self, status: int | None = 5, page_size: int = 20) -> list[dict[str, Any]]:
        now = time.time()
        if status == 5 and self._products_cache and now - self._products_cache[0] < 45.0:
            return self._products_cache[1][:page_size]

        page_size = max(1, min(int(page_size or 20), 30))
        product_ids: list[str] = []
        seen: set[str] = set()
        if status is None:
            # 商家全状态列表：同时拉取不限状态 + 常见下架/草稿状态，去重合并
            queries = [
                {"page_size": page_size},
                {"status": 5, "page_size": page_size},
                {"status": 11, "page_size": page_size},
                {"status": 12, "page_size": page_size},
                {"status": 0, "page_size": page_size},
            ]
            raw_list = await asyncio.gather(
                *(self._post_api_raw("/channels/ec/product/list/get", q) for q in queries),
                return_exceptions=True,
            )
            for item in raw_list:
                if isinstance(item, dict) and item.get("errcode", 0) == 0:
                    for pid in item.get("product_ids") or []:
                        s = str(pid)
                        if s not in seen:
                            seen.add(s)
                            product_ids.append(s)
        else:
            data = await self._post_api("/channels/ec/product/list/get", {"status": int(status), "page_size": page_size})
            for pid in data.get("product_ids") or []:
                s = str(pid)
                if s not in seen:
                    seen.add(s)
                    product_ids.append(s)

        if not product_ids:
            return []

        async def _fetch_one(pid: str) -> dict[str, Any] | None:
            try:
                detail = await self._post_api("/channels/ec/product/get", {"product_id": pid, "data_type": 3})
                product = detail.get("product") or detail.get("edit_product")
                if not product:
                    return None
                norm = self._normalize_product(product)
                edit_p = detail.get("edit_product") or {}
                if edit_p:
                    es = int(edit_p.get("edit_status", 0) or 0)
                    norm["edit_status"] = es
                    norm["edit_status_text"] = self.EDIT_STATUS_MAP.get(es, f"编辑状态:{es}")
                    if not norm["name"] and edit_p.get("title"):
                        norm["name"] = edit_p.get("title", "")
                return norm
            except Exception:
                return {"product_id": pid, "name": f"商品 {pid}", "price": 0.0, "stock": {}, "total_stock": 0}

        results = await asyncio.gather(*(_fetch_one(pid) for pid in product_ids[:page_size]))
        out = [r for r in results if r is not None]
        if status == 5:
            self._products_cache = (now, out)
        return out

    async def get_product_detail(self, product_id: str, data_type: int = 3) -> dict[str, Any]:
        pid_str = str(product_id).strip()
        if not pid_str:
            return {}
        raw = await self._post_api_raw("/channels/ec/product/get", {"product_id": pid_str, "data_type": int(data_type)})
        if raw.get("errcode", 0) != 0:
            return {
                "ok": False,
                "errcode": raw.get("errcode"),
                "errmsg": self._explain_product_error(int(raw.get("errcode") or 0), str(raw.get("errmsg") or "")),
            }
        product = raw.get("product") or {}
        edit_product = raw.get("edit_product") or {}
        base_obj = product or edit_product
        if not base_obj:
            return {}
        norm = self._normalize_product(base_obj)
        edit_status = int(edit_product.get("edit_status", 0) or 0) if edit_product else 0
        norm.update(
            {
                "ok": True,
                "edit_status": edit_status,
                "edit_status_text": self.EDIT_STATUS_MAP.get(edit_status, f"状态:{edit_status}"),
                "audit_info": raw.get("audit_info") or {},
                "after_sale_info": base_obj.get("after_sale_info") or {},
                "brand_id": str(base_obj.get("brand_id") or ""),
                "deliver_method": base_obj.get("deliver_method", 0),
                "has_online": bool(product),
                "has_draft": bool(edit_product),
            }
        )
        return norm

    async def list_product(self, product_id: str) -> dict[str, Any]:
        pid = str(product_id).strip()
        if not pid:
            return {"ok": False, "errcode": -1, "errmsg": "缺少 product_id"}
        detail = await self.get_product_detail(pid, data_type=3)
        if detail.get("ok") is False:
            return detail
        if not detail:
            return {"ok": False, "errcode": 10020052, "errmsg": f"商品 {pid} 不存在"}
        cur_status = int(detail.get("status", 0) or 0)
        edit_status = int(detail.get("edit_status", 0) or 0)
        if cur_status == 5:
            return {
                "ok": True,
                "errcode": 0,
                "already_in_state": True,
                "product_id": pid,
                "name": detail.get("name", ""),
                "status": 5,
                "sale_status": "在售",
                "message": "商品当前已在售，无需重复上架",
            }
        if edit_status in (2, 7):
            return {
                "ok": False,
                "errcode": 10020047,
                "errmsg": f"商品当前处于「{detail.get('edit_status_text')}」，请待审核/上传完成后再尝试上架",
            }
        if cur_status in (13, 20):
            return {
                "ok": False,
                "errcode": 10020053,
                "errmsg": f"商品当前处于「{detail.get('sale_status')}」，无法通过 API 直接上架，请在微信小店后台处理申诉",
            }
        res = await self._post_api_raw("/channels/ec/product/listing", {"product_id": pid})
        if res.get("errcode", 0) != 0:
            return {
                "ok": False,
                "errcode": res.get("errcode"),
                "errmsg": self._explain_product_error(int(res.get("errcode") or 0), str(res.get("errmsg") or "")),
            }
        self._invalidate_product_caches(pid)
        return {
            "ok": True,
            "errcode": 0,
            "product_id": pid,
            "name": detail.get("name", ""),
            "status": 5,
            "sale_status": "在售（已提交上架）",
            "message": f"商品「{detail.get('name') or pid}」已成功调用上架接口",
        }

    async def delist_product(self, product_id: str) -> dict[str, Any]:
        pid = str(product_id).strip()
        if not pid:
            return {"ok": False, "errcode": -1, "errmsg": "缺少 product_id"}
        detail = await self.get_product_detail(pid, data_type=3)
        if detail.get("ok") is False:
            return detail
        if not detail:
            return {"ok": False, "errcode": 10020052, "errmsg": f"商品 {pid} 不存在"}
        cur_status = int(detail.get("status", 0) or 0)
        if cur_status == 11:
            return {
                "ok": True,
                "errcode": 0,
                "already_in_state": True,
                "product_id": pid,
                "name": detail.get("name", ""),
                "status": 11,
                "sale_status": "自主下架",
                "message": "商品已处于自主下架状态，无需重复操作",
            }
        if cur_status != 5:
            return {
                "ok": False,
                "errcode": 10020065,
                "errmsg": f"商品当前状态为「{detail.get('sale_status')}」，仅在售商品可执行下架",
            }
        res = await self._post_api_raw("/channels/ec/product/delisting", {"product_id": pid})
        if res.get("errcode", 0) != 0:
            return {
                "ok": False,
                "errcode": res.get("errcode"),
                "errmsg": self._explain_product_error(int(res.get("errcode") or 0), str(res.get("errmsg") or "")),
            }
        self._invalidate_product_caches(pid)
        return {
            "ok": True,
            "errcode": 0,
            "product_id": pid,
            "name": detail.get("name", ""),
            "status": 11,
            "sale_status": "自主下架",
            "message": f"商品「{detail.get('name') or pid}」已成功下架",
        }

    async def list_authorized_categories(self, keyword: str = "") -> list[dict[str, Any]]:
        """获取店铺已开通的叶子类目列表，并自动补全三级类目链 [L1, L2, L3]"""
        now = time.time()
        if not self._auth_cats_cache or now - self._auth_cats_cache[0] >= 1800.0:
            auth_raw = await self._post_api_raw("/channels/ec/category/list/get", {})
            auth_ids = [str(item.get("cat_id", "")) for item in (auth_raw.get("list") or []) if item.get("cat_id")]
            auth_set = set(auth_ids)

            # 尝试一次拉取类目全树（体积较大，超时放宽至 25s 并缓存 30 分钟），解析完整 L1->L2->L3 路径
            nodes: dict[str, dict[str, Any]] = {}
            try:
                tree_raw = await self._post_api_raw("/shop/ec/category/all", {}, timeout=25.0)
                if tree_raw.get("errcode", 0) != 0:
                    tree_raw = await self._post_api_raw("/channels/ec/category/all", {}, timeout=25.0)
            except Exception:
                tree_raw = {"errcode": -1}
            if tree_raw.get("errcode", 0) == 0:
                for entry in tree_raw.get("cats") or []:
                    for item in entry.get("cat_and_qua") or []:
                        c = item.get("cat") or {}
                        cid = str(c.get("cat_id", ""))
                        if cid:
                            nodes[cid] = {
                                "cat_id": cid,
                                "name": str(c.get("name") or ""),
                                "f_cat_id": str(c.get("f_cat_id") or "0"),
                                "level": int(c.get("level", 0) or 0),
                            }

            resolved: list[dict[str, Any]] = []
            missing_ids: list[str] = []
            for cid in auth_ids:
                if cid in nodes:
                    chain: list[dict[str, str]] = []
                    names: list[str] = []
                    cur = cid
                    guard = 0
                    while cur and cur != "0" and cur in nodes and guard < 6:
                        n = nodes[cur]
                        chain.append({"cat_id": n["cat_id"]})
                        names.append(n["name"])
                        cur = n["f_cat_id"]
                        guard += 1
                    chain.reverse()
                    names.reverse()
                    resolved.append(
                        {
                            "cat_id": cid,
                            "name": nodes[cid]["name"],
                            "full_path": " > ".join(names),
                            "cats": chain,
                        }
                    )
                else:
                    missing_ids.append(cid)

            # 兜底：若类目全树接口不可用，并发通过 category/detail 补全名称
            if missing_ids:
                async def _fetch_cat_name(cid: str) -> dict[str, Any]:
                    d = await self._post_api_raw("/channels/ec/category/detail", {"cat_id": cid})
                    info = d.get("info") or {}
                    return {
                        "cat_id": cid,
                        "name": str(info.get("name") or f"类目{cid}"),
                        "full_path": str(info.get("name") or f"类目{cid}"),
                        "cats": [{"cat_id": cid}],
                    }

                extra = await asyncio.gather(*(_fetch_cat_name(c) for c in missing_ids[:40]))
                resolved.extend(extra)

            # 确保只保留店铺已开通的类目
            resolved = [r for r in resolved if r["cat_id"] in auth_set]
            self._auth_cats_cache = (now, resolved)

        items = self._auth_cats_cache[1]
        kw = (keyword or "").strip().lower()
        if not kw:
            return list(items)
        return [
            c for c in items
            if kw in c["name"].lower() or kw in c["full_path"].lower() or kw == c["cat_id"]
        ]

    async def get_category_rule(self, cat_id: str) -> dict[str, Any]:
        cid = str(cat_id).strip()
        if not cid:
            return {"ok": False, "errmsg": "缺少 cat_id"}
        raw = await self._post_api_raw("/channels/ec/category/detail", {"cat_id": cid})
        if raw.get("errcode", 0) != 0:
            return {
                "ok": False,
                "errcode": raw.get("errcode"),
                "errmsg": self._explain_product_error(int(raw.get("errcode") or 0), str(raw.get("errmsg") or "")),
            }
        info = raw.get("info") or {}
        attr = raw.get("attr") or {}
        prod_attrs = attr.get("product_attr_list") or attr.get("new_attr_list") or []
        req_attrs: list[dict[str, Any]] = []
        opt_attrs: list[dict[str, Any]] = []
        for a in prod_attrs:
            entry = {
                "name": str(a.get("name") or ""),
                "type": str(a.get("type") or "string"),
                "options": [v.strip() for v in str(a.get("value") or "").split(";") if v.strip()],
                "hint": str(a.get("hint") or ""),
            }
            if a.get("is_required"):
                req_attrs.append(entry)
            else:
                opt_attrs.append(entry)

        sale_attrs = [
            {
                "name": str(a.get("name") or ""),
                "type": str(a.get("type") or "string"),
                "is_required": bool(a.get("is_required")),
                "options": [v.strip() for v in str(a.get("value") or "").split(";") if v.strip()],
            }
            for a in (attr.get("sale_attr_list") or [])
        ]
        quas = raw.get("product_qua_list") or []
        mandatory_quas = [str(q.get("name") or "") for q in quas if q.get("mandatory")]

        # 顺带尝试匹配该 cat_id 的三级类目链
        cats_chain = [{"cat_id": cid}]
        try:
            auth_cats = await self.list_authorized_categories()
            for c in auth_cats:
                if c["cat_id"] == cid and c.get("cats"):
                    cats_chain = c["cats"]
                    break
        except Exception:
            pass

        deposit_cents = int(attr.get("deposit", 0) or 0)
        return {
            "ok": True,
            "cat_id": cid,
            "name": str(info.get("name") or ""),
            "cats": cats_chain,
            "deposit_yuan": round(deposit_cents / 100.0, 2),
            "is_limit_brand": bool(attr.get("is_limit_brand", False)),
            "seven_day_return": bool(attr.get("seven_day_return", True)),
            "required_attrs": req_attrs,
            "optional_attrs": opt_attrs,
            "sale_attrs": sale_attrs,
            "mandatory_quas": mandatory_quas,
        }

    async def get_default_logistics_and_address(self) -> dict[str, Any]:
        now = time.time()
        if self._logistics_cache and now - self._logistics_cache[0] < 600.0:
            return self._logistics_cache[1]

        templates: list[dict[str, Any]] = []
        default_tpl: dict[str, Any] | None = None
        tpl_list_raw = await self._post_api_raw(
            "/channels/ec/merchant/getfreighttemplatelist", {"offset": 0, "limit": 20}
        )
        for tid in (tpl_list_raw.get("template_id_list") or [])[:10]:
            det = await self._post_api_raw(
                "/channels/ec/merchant/getfreighttemplatedetail", {"template_id": str(tid)}
            )
            ft = det.get("freight_template") or {}
            if ft:
                item = {
                    "template_id": str(ft.get("template_id") or tid),
                    "name": str(ft.get("name") or ""),
                    "is_default": bool(ft.get("is_default", False)),
                    "valuation_type": str(ft.get("valuation_type") or ""),
                    "shipping_method": str(ft.get("shipping_method") or ""),
                }
                templates.append(item)
                if item["is_default"] and default_tpl is None:
                    default_tpl = item
        if default_tpl is None and templates:
            default_tpl = templates[0]

        addresses: list[dict[str, Any]] = []
        default_addr: dict[str, Any] | None = None
        addr_list_raw = await self._post_api_raw(
            "/channels/ec/merchant/address/list", {"offset": 0, "limit": 10}
        )
        for aid in (addr_list_raw.get("address_id_list") or [])[:10]:
            adet = await self._post_api_raw(
                "/channels/ec/merchant/address/get", {"address_id": str(aid)}
            )
            ad = adet.get("address_detail") or {}
            info = ad.get("address_info") or {}
            item = {
                "address_id": str(ad.get("address_id") or aid),
                "province": str(info.get("province_name") or ""),
                "city": str(info.get("city_name") or ""),
                "county": str(info.get("county_name") or ""),
                "default_send": bool(ad.get("default_send", False)),
                "default_recv": bool(ad.get("default_recv", False)),
            }
            addresses.append(item)
            if (item["default_recv"] or item["default_send"]) and default_addr is None:
                default_addr = item
        if default_addr is None and addresses:
            default_addr = addresses[0]

        res = {
            "default_template": default_tpl,
            "templates": templates,
            "default_address": default_addr,
            "addresses": addresses,
        }
        self._logistics_cache = (now, res)
        return res

    async def upload_product_image(self, image_bytes: bytes, filename: str = "product.png") -> dict[str, Any]:
        if not image_bytes:
            return {"ok": False, "errcode": -1, "errmsg": "图片内容为空"}
        if len(image_bytes) > 10 * 1024 * 1024:
            return {"ok": False, "errcode": -1, "errmsg": "图片体积超过 10MB 限制"}
        w, h, mime = _detect_image_meta(image_bytes, filename)
        client = self._get_client()
        last_err: dict[str, Any] = {"ok": False, "errcode": -1, "errmsg": "上传失败"}

        for path in ("/shop/ec/basics/img/upload", "/channels/ec/basics/img/upload"):
            for force in (False, True):
                token = await self.get_access_token(force_refresh=force)
                resp = await client.post(
                    f"{self.BASE_URL}{path}",
                    params={
                        "access_token": token,
                        "upload_type": 0,
                        "resp_type": 1,
                        "width": w,
                        "height": h,
                    },
                    files={"media": (filename or "product.png", image_bytes, mime)},
                    timeout=30.0,
                )
                resp.raise_for_status()
                data = resp.json()
                ec = int(data.get("errcode", 0) or 0)
                if ec in (40001, 42001) and not force:
                    continue
                if ec == 40066:
                    break
                if ec != 0:
                    last_err = {
                        "ok": False,
                        "errcode": ec,
                        "errmsg": self._explain_product_error(ec, str(data.get("errmsg") or "")),
                    }
                    return last_err
                pic = data.get("pic_file") or {}
                img_url = str(pic.get("img_url") or "")
                if not img_url:
                    return {"ok": False, "errcode": -1, "errmsg": f"上传成功但未返回 img_url: {data}"}
                return {
                    "ok": True,
                    "errcode": 0,
                    "img_url": img_url,
                    "media_id": str(pic.get("media_id") or ""),
                    "width": w,
                    "height": h,
                    "filename": filename,
                }
        return last_err

    async def create_product(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = dict(payload or {})
        title = str(body.get("title") or "").strip()
        if not title:
            return {"ok": False, "errcode": -1, "errmsg": "缺少必填字段 title（商品标题）"}
        body["title"] = title[:60]
        if body.get("short_title"):
            body["short_title"] = str(body["short_title"]).strip()[:20]

        # 主图去重并校验至少 3 张
        dedup_imgs: list[str] = []
        for u in body.get("head_imgs") or []:
            su = str(u).strip()
            if su and su not in dedup_imgs:
                dedup_imgs.append(su)
        if len(dedup_imgs) < 3:
            return {"ok": False, "errcode": -1, "errmsg": f"微信小店要求至少 3 张不重复主图（当前 {len(dedup_imgs)} 张）"}
        body["head_imgs"] = dedup_imgs[:9]

        skus = body.get("skus") or []
        if not skus:
            return {"ok": False, "errcode": -1, "errmsg": "至少需要配置 1 个 SKU（含售价和库存）"}

        # 自动补全默认运费模板、默认售后地址、无品牌 ID、发货方式与七天无理由
        defaults = await self.get_default_logistics_and_address()
        body.setdefault("brand_id", "2100000000")
        body.setdefault("deliver_method", 0)
        body.setdefault("listing", 1)
        body.setdefault("extra_service", {"seven_day_return": 1})

        if int(body.get("deliver_method", 0)) == 0:
            exp = dict(body.get("express_info") or {})
            if not exp.get("template_id") and defaults.get("default_template"):
                exp["template_id"] = defaults["default_template"]["template_id"]
            exp.setdefault("weight", 200)
            body["express_info"] = exp

        if not body.get("after_sale_info") and defaults.get("default_address"):
            body["after_sale_info"] = {"after_sale_address_id": defaults["default_address"]["address_id"]}

        # 若仅传了叶子类目 cat_id，自动补齐完整三级类目链
        cats = body.get("cats") or []
        if len(cats) == 1 and cats[0].get("cat_id"):
            leaf_id = str(cats[0]["cat_id"])
            for c in await self.list_authorized_categories():
                if c["cat_id"] == leaf_id and len(c.get("cats") or []) >= 2:
                    body["cats"] = c["cats"]
                    break

        res = await self._post_api_raw("/channels/ec/product/add", body)
        ec = int(res.get("errcode", 0) or 0)
        if ec != 0:
            return {
                "ok": False,
                "errcode": ec,
                "errmsg": self._explain_product_error(ec, str(res.get("errmsg") or "")),
            }

        self._invalidate_product_caches()
        data = res.get("data") or {}
        pid = str(data.get("product_id") or "")
        listing = int(body.get("listing", 1))
        return {
            "ok": True,
            "errcode": 0,
            "product_id": pid,
            "create_time": str(data.get("create_time") or ""),
            "listing": listing,
            "title": body["title"],
            "template_id": (body.get("express_info") or {}).get("template_id", ""),
            "after_sale_address_id": (body.get("after_sale_info") or {}).get("after_sale_address_id", ""),
            "message": (
                f"商品「{body['title']}」已成功创建并提交审核上架（product_id={pid}）"
                if listing == 1
                else f"商品草稿「{body['title']}」已创建（product_id={pid}）"
            ),
        }

    async def get_product_stock(self, product_id: str) -> dict[str, Any]:
        pid_str = str(product_id)
        now = time.time()
        cached = self._stock_cache.get(pid_str)
        if cached and now - cached[0] < 45.0:
            return cached[1]

        detail = await self._post_api("/channels/ec/product/get", {"product_id": pid_str, "data_type": 1})
        product = detail.get("product")
        if not product:
            return {}

        skus = [sku for sku in (product.get("skus") or []) if sku.get("sku_id")]

        async def _fetch_sku(sku: dict[str, Any]) -> tuple[str, int]:
            sku_id = str(sku.get("sku_id", ""))
            try:
                sdata = await self._post_api(
                    "/channels/ec/product/stock/get",
                    {"product_id": pid_str, "sku_id": sku_id},
                )
                return sku_id, int((sdata.get("data") or {}).get("total_stock_num", sku.get("stock_num", 0)))
            except Exception:
                return sku_id, int(sku.get("stock_num", 0) or 0)

        pairs = await asyncio.gather(*(_fetch_sku(s) for s in skus)) if skus else []
        live_stocks = dict(pairs)
        normalized = self._normalize_product(product, live_stocks=live_stocks)
        self._stock_cache[pid_str] = (now, normalized)
        return normalized

    async def list_orders(self, buyer_id: str) -> list[dict[str, Any]]:
        # 微信小店 order/list/get 需要 create_time_range（近 7 天）并按当前 buyer openid 过滤防止越权
        now = int(time.time())
        data = await self._post_api(
            "/channels/ec/order/list/get",
            {
                "create_time_range": {"start_time": now - 7 * 86400, "end_time": now},
                "openid": buyer_id,
                "page_size": 10,
            },
        )
        order_ids = data.get("order_id_list") or []
        orders: list[dict[str, Any]] = []
        for oid in order_ids[:5]:
            try:
                detail = await self.get_order(buyer_id, str(oid))
                if detail:
                    orders.append(detail)
            except Exception:
                orders.append({"order_id": str(oid)})
        return orders

    ORDER_STATUS_MAP: dict[int, str] = {
        10: "待付款（买家尚未支付，不可退款，可去支付或取消订单）",
        20: "待发货（买家已支付，等待商家发货/安排服务）",
        21: "部分发货",
        30: "待收货（已发货/服务中）",
        100: "已完成",
        200: "已取消（全部商品售后完成）",
        250: "已取消（未付款用户主动取消或超时关闭）",
    }

    @classmethod
    def _normalize_order(cls, order: dict[str, Any]) -> dict[str, Any]:
        """将微信小店原始订单结构精简并翻译数字状态码，避免 LLM 误读 status=10 为已支付"""
        status_code = int(order.get("status", 0) or 0)
        detail = order.get("order_detail") or {}
        price_info = detail.get("price_info") or {}
        delivery_info = detail.get("delivery_info") or {}
        addr = delivery_info.get("address_info") or {}
        products = []
        for p in detail.get("product_infos") or []:
            products.append(
                {
                    "product_id": str(p.get("product_id", "")),
                    "title": p.get("title", ""),
                    "count": int(p.get("sku_cnt", 1) or 1),
                    "sale_price_yuan": round(int(p.get("sale_price", 0) or 0) / 100.0, 2),
                    "real_price_yuan": round(int(p.get("real_price", 0) or 0) / 100.0, 2),
                }
            )

        area = "".join(
            str(addr.get(k, "") or "")
            for k in ("province_name", "city_name", "county_name")
        )
        return {
            "order_id": str(order.get("order_id", "")),
            "status_code": status_code,
            "status_text": cls.ORDER_STATUS_MAP.get(status_code, f"未知状态({status_code})"),
            "is_paid": status_code in (20, 21, 30, 100),
            "products": products,
            "order_price_yuan": round(int(price_info.get("order_price", 0) or 0) / 100.0, 2),
            "product_price_yuan": round(int(price_info.get("product_price", 0) or 0) / 100.0, 2),
            "discounted_price_yuan": round(int(price_info.get("discounted_price", 0) or 0) / 100.0, 2),
            "delivery_area": area or "未填写地址",
            "create_time": order.get("create_time", 0),
        }

    async def get_order(self, buyer_id: str, order_id: str) -> dict[str, Any] | None:
        data = await self._post_api("/channels/ec/order/get", {"order_id": order_id})
        order = data.get("order")
        if not order:
            return None
        # Fail-Closed 身份强隔离：必须明确存在 openid 且与当前买家完全一致，绝不放行空 openid
        if not order.get("openid") or order.get("openid") != buyer_id:
            return None
        return self._normalize_order(order)

    async def list_aftersales(self, buyer_id: str) -> list[dict[str, Any]]:
        # 微信小店 getaftersalelist 限制时间跨度不得超过 24 小时
        now = int(time.time())
        data = await self._post_api(
            "/channels/ec/aftersale/getaftersalelist",
            {
                "begin_create_time": now - 23 * 3600,
                "end_create_time": now,
            },
        )
        as_ids = data.get("after_sale_order_id_list") or []
        matched: list[dict[str, Any]] = []
        for as_id in as_ids[:5]:
            try:
                detail = await self._post_api(
                    "/channels/ec/aftersale/getaftersaleorder",
                    {"after_sale_order_id": str(as_id)},
                )
                order = detail.get("after_sale_order") or {}
                # Fail-Closed 身份强隔离：仅匹配明确归属当前买家的售后单
                if order and order.get("openid") == buyer_id:
                    refund_cents = int((order.get("refund_info") or {}).get("amount", 0) or 0)
                    matched.append(
                        {
                            "aftersale_order_id": str(as_id),
                            "order_id": str(order.get("order_id", "")),
                            "status": str(order.get("status", "")),
                            "amount": round(refund_cents / 100.0, 2),
                            "reason": str(order.get("reason_text", "")),
                        }
                    )
            except Exception:
                continue
        return matched

    async def accept_aftersale(self, aftersale_order_id: str) -> dict[str, Any]:
        return await self._post_api(
            "/channels/ec/aftersale/acceptapply",
            {"after_sale_order_id": aftersale_order_id},
        )

    async def reject_aftersale(self, aftersale_order_id: str, reason: str) -> dict[str, Any]:
        return await self._post_api(
            "/channels/ec/aftersale/rejectapply",
            {"after_sale_order_id": aftersale_order_id, "reject_reason": reason},
        )

    async def download_media(self, media_id: str) -> bytes | None:
        """按 media_id 下载买家发送的微信小店临时图片（支持 Token 失效刷新重试，限 5MB 以内）"""
        if not media_id:
            return None
        client = self._get_client()
        for force in (False, True):
            try:
                token = await self.get_access_token(force_refresh=force)
                resp = await client.get(
                    f"{self.BASE_URL}/cgi-bin/media/get",
                    params={"access_token": token, "media_id": media_id},
                )
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "").lower()
                if "json" in ctype or "text" in ctype:
                    try:
                        err = resp.json()
                        if err.get("errcode") in (40001, 42001) and not force:
                            continue
                    except Exception:
                        pass
                    return None
                if len(resp.content) > 5 * 1024 * 1024:
                    return None
                return resp.content
            except Exception:
                return None
        return None
