import asyncio
import time
import uuid
from typing import Any

import httpx

from src.channels.base import ChannelAdapter


class WeChatShopError(RuntimeError):
    """微信小店 OpenAPI 调用异常"""


class WeChatShopAdapter(ChannelAdapter):
    """
    真实微信小店 OpenAPI 适配器：
    - 使用官方推荐的 stable_token（自动缓存与提前续期，避免多处刷新冲突）
    - 封装客服发消息、商品、库存、订单、售后接口
    """

    BASE_URL = "https://api.weixin.qq.com"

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

    async def _post_api(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        token = await self.get_access_token()
        url = f"{self.BASE_URL}{path}"
        client = self._get_client()
        resp = await client.post(url, params={"access_token": token}, json=payload)
        resp.raise_for_status()
        data = resp.json()

        # Token 失效码（40001 / 42001）自动刷新重试一次
        if data.get("errcode") in (40001, 42001):
            token = await self.get_access_token(force_refresh=True)
            resp = await client.post(url, params={"access_token": token}, json=payload)
            resp.raise_for_status()
            data = resp.json()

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

        return {
            "product_id": str(product.get("product_id", "")),
            "name": product.get("title", ""),
            "sale_status": "在售" if int(product.get("status", 5) or 5) == 5 else f"状态码:{product.get('status')}",
            "price_yuan": round(min_price_cents / 100.0, 2),
            "price": round(min_price_cents / 100.0, 2),
            "attrs": attrs,
            "stock": stock_map,
            "total_stock": sum(stock_map.values()),
            "skus": skus_norm,
        }

    async def list_products(self) -> list[dict[str, Any]]:
        now = time.time()
        if self._products_cache and now - self._products_cache[0] < 45.0:
            return self._products_cache[1]

        data = await self._post_api("/channels/ec/product/list/get", {"status": 5, "page_size": 10})
        product_ids = [str(pid) for pid in (data.get("product_ids") or [])]
        if not product_ids:
            return []

        async def _fetch_one(pid: str) -> dict[str, Any] | None:
            try:
                detail = await self._post_api("/channels/ec/product/get", {"product_id": pid, "data_type": 1})
                product = detail.get("product")
                if not product:
                    return None
                return self._normalize_product(product)
            except Exception:
                return {"product_id": pid, "name": f"商品 {pid}", "price": 0.0, "stock": {}, "total_stock": 0}

        results = await asyncio.gather(*(_fetch_one(pid) for pid in product_ids[:10]))
        out = [r for r in results if r is not None]
        self._products_cache = (now, out)
        return out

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
