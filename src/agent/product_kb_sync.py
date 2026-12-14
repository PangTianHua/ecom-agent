from __future__ import annotations

from typing import Any

from src.rag import LocalKnowledgeRAG


def product_kb_doc_id(product_id: str) -> str:
    return f"product_{str(product_id).strip()}"


async def remove_product_from_rag(rag: LocalKnowledgeRAG | None, product_id: str) -> dict[str, Any]:
    pid = str(product_id or "").strip()
    if rag is None or not pid:
        return {"synced": False, "action": "skipped", "doc_id": ""}
    doc_id = product_kb_doc_id(pid)
    try:
        deleted = await rag.adelete_doc(doc_id)
        return {"synced": True, "action": "removed" if deleted else "not_present", "doc_id": doc_id}
    except Exception as exc:
        return {"synced": False, "action": "remove_error", "doc_id": doc_id, "error": str(exc)[:160]}


async def sync_product_to_rag(rag: LocalKnowledgeRAG | None, product: dict[str, Any]) -> dict[str, Any]:
    """
    将商家发品/改品/改库存/上架变更自动同步到客服 RAG 知识库，确保买家问答价格与规格始终最新；
    下架/删除/非在售商品自动从 RAG 剔除，避免买家检索到已下架商品。
    """
    if rag is None or not isinstance(product, dict):
        return {"synced": False, "action": "skipped", "doc_id": ""}

    pid = str(product.get("product_id") or "").strip()
    if not pid:
        return {"synced": False, "action": "skipped", "doc_id": ""}

    status = int(product.get("status", 5) if product.get("status") is not None else 5)
    if status != 5:
        return await remove_product_from_rag(rag, pid)

    name = str(product.get("name") or product.get("title") or pid).strip()
    sale_status = str(product.get("sale_status") or "在售").strip()
    price_yuan = product.get("price_yuan", product.get("price", 0.0))

    lines = [
        f"商品ID：{pid}",
        f"商品名称：{name}",
        f"销售状态：{sale_status}",
        f"页面实时最低价：¥{price_yuan}",
    ]

    skus = product.get("skus") or []
    if isinstance(skus, list) and skus:
        sku_parts: list[str] = []
        for s in skus[:10]:
            if not isinstance(s, dict):
                continue
            spec = str(s.get("spec") or "标准款").strip()
            p_y = s.get("price")
            if p_y is None and s.get("sale_price") is not None:
                p_y = round(int(s.get("sale_price") or 0) / 100.0, 2)
            stk = s.get("stock_num", 0)
            sku_parts.append(f"{spec}(¥{p_y}, 库存{stk})")
        if sku_parts:
            lines.append("SKU规格与库存：" + "；".join(sku_parts))

    attrs = product.get("attrs")
    if isinstance(attrs, dict) and attrs:
        attr_pairs = [f"{k}={v}" for k, v in list(attrs.items())[:12] if k and v]
        if attr_pairs:
            lines.append("核心属性参数：" + "，".join(attr_pairs))

    aftersale = str(product.get("aftersale_desc") or "").strip()
    if aftersale:
        lines.append(f"售后说明：{aftersale[:200]}")

    doc_id = product_kb_doc_id(pid)
    tags = [pid, name[:16], "商品", "价格", "规格", "库存"]
    try:
        res = await rag.aupsert_and_sync(
            doc_id=doc_id,
            title=f"商品档案：{name[:60]}",
            category="商品动态档案",
            tags=tags,
            content="\n".join(lines),
        )
        return {
            "synced": True,
            "action": "upserted",
            "doc_id": doc_id,
            "vector_synced": res.get("sync", {}).get("synced", 0),
        }
    except Exception as exc:
        return {"synced": False, "action": "upsert_error", "doc_id": doc_id, "error": str(exc)[:160]}
