from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from src.agent.compliance import ProductComplianceChecker
from src.channels.base import ChannelAdapter

if TYPE_CHECKING:
    from src.storage import Storage


async def build_product_audit_diagnosis(
    adapter: ChannelAdapter,
    storage: Storage | None,
    product_id: str,
) -> dict[str, Any]:
    """
    汇总商品审核失败诊断报告：
    1. 商品实时草稿/线上详情（edit_status、info_score、属性、SKU、主图）
    2. 本地持久化审核驳回台账（product_spu_audit 回调或人工录入）
    3. 微信官方受限场景、类目错放检测、发品前权限/保证金校验、类目资质清单
    4. 确定性合规质检（无品牌商标词、3C 充电头搭售、极限词等）
    5. Webhook 回调连通性体检与可执行整改建议
    """
    pid = str(product_id or "").strip()
    if not pid:
        return {"ok": False, "errmsg": "缺少 product_id"}

    detail = await adapter.get_product_detail(pid, data_type=2)
    if not detail or detail.get("ok") is False:
        fallback = await adapter.get_product_detail(pid, data_type=3)
        if fallback and fallback.get("ok") is not False:
            detail = fallback

    if not detail or detail.get("ok") is False:
        return {
            "ok": False,
            "product_id": pid,
            "errmsg": str((detail or {}).get("errmsg") or f"未找到商品 {pid}"),
        }

    cats = detail.get("cats") or []
    leaf_cat_id = ""
    if isinstance(cats, list) and cats:
        last_cat = cats[-1]
        if isinstance(last_cat, dict):
            leaf_cat_id = str(last_cat.get("cat_id") or "").strip()
    if not leaf_cat_id:
        leaf_cat_id = str(detail.get("cat_id") or "").strip()

    title = str(detail.get("name") or detail.get("title") or "").strip()
    short_title = str(detail.get("short_title") or "").strip()
    head_imgs = [str(u).strip() for u in (detail.get("head_imgs") or []) if str(u).strip()]
    desc_info = detail.get("desc_info") if isinstance(detail.get("desc_info"), dict) else {}
    desc_text = str(desc_info.get("desc") or detail.get("desc_text") or "").strip()
    aftersale_desc = str(detail.get("aftersale_desc") or "").strip()
    brand_id = str(detail.get("brand_id") or "").strip()
    attrs = detail.get("attrs")
    skus = detail.get("skus") if isinstance(detail.get("skus"), list) else []

    audit_history = storage.list_product_audit_records(pid, limit=10) if storage is not None else []

    async def _noop(val: dict[str, Any]) -> dict[str, Any]:
        return val

    tasks = [
        adapter.get_product_restricted_info([pid]),
        adapter.category_precheck(leaf_cat_id) if leaf_cat_id else _noop({"ok": True, "all_pass": True, "fail_reasons": []}),
        adapter.get_category_rule(leaf_cat_id) if leaf_cat_id else _noop({"ok": False, "errmsg": "未知类目"}),
        adapter.check_product_category_match(title, head_imgs, leaf_cat_id)
        if (title and leaf_cat_id)
        else _noop({"ok": True, "wrong_cat": False}),
    ]
    restricted_res, precheck_res, cat_rule_res, cat_match_res = await asyncio.gather(
        *tasks, return_exceptions=True
    )
    if isinstance(restricted_res, Exception):
        restricted_res = {"ok": False, "errmsg": str(restricted_res), "items": []}
    if isinstance(precheck_res, Exception):
        precheck_res = {"ok": False, "errmsg": str(precheck_res), "all_pass": True, "fail_reasons": []}
    if isinstance(cat_rule_res, Exception):
        cat_rule_res = {"ok": False, "errmsg": str(cat_rule_res)}
    if isinstance(cat_match_res, Exception):
        cat_match_res = {"ok": False, "errmsg": str(cat_match_res), "wrong_cat": False}

    compliance_report = ProductComplianceChecker.check_product(
        title=title,
        short_title=short_title,
        desc_text=desc_text,
        aftersale_desc=aftersale_desc,
        attrs=attrs,
        skus=skus,
        require_title=False,
        brand_id=brand_id,
        cat_id=leaf_cat_id,
    )

    last_webhook_ts = int(storage.get_setting("last_wechat_webhook_ts", "0") or "0") if storage is not None else 0
    last_webhook_event = storage.get_setting("last_wechat_webhook_event", "") if storage is not None else ""
    edit_status = int(detail.get("edit_status", 0) or 0)
    reject_records = [r for r in audit_history if int(r.get("status", 0) or 0) in (2, 13, 14, 15, 20) and r.get("reason")]

    webhook_warning = ""
    if edit_status == 3 and not reject_records:
        if last_webhook_ts <= 0:
            webhook_warning = (
                "微信小店主动拉取接口不返回驳回原因文本，且系统尚未收到过任何微信回调。"
                "请确认微信小店后台的消息推送 URL 已更新为当前公网地址；下方已根据官方校验与合规扫描自动推断高危原因。"
            )
        else:
            age_h = round(max(0.0, time.time() - last_webhook_ts) / 3600.0, 1)
            webhook_warning = (
                f"当前未收到商品 {pid} 的 product_spu_audit 审核驳回回调（最近一次回调距今 {age_h}h，事件：{last_webhook_event or '未知'}）。"
                "下方已结合官方检测与合规规则给出高危原因推断。"
            )

    suspected_causes: list[dict[str, Any]] = []
    recommended_actions: list[str] = []

    def _add_action(act: str) -> None:
        s = str(act or "").strip()
        if s and s not in recommended_actions:
            recommended_actions.append(s)

    # 1. 最高置信度：真实回调或人工录入的驳回记录
    for rec in reject_records[:3]:
        src_label = "人工录入驳回说明" if rec.get("event_type") == "manual_note" else "微信审核回调"
        suspected_causes.append(
            {
                "confidence": "high",
                "source": src_label,
                "field": ", ".join([fi.get("field", "") for fi in (rec.get("failed_items") or []) if fi.get("field")]),
                "detail": rec.get("reason", ""),
                "suggestion": rec.get("fix_hint", ""),
            }
        )
        if rec.get("fix_hint"):
            _add_action(rec["fix_hint"])

    # 2. 类目错放 / 发品前权限与保证金校验失败
    if isinstance(cat_match_res, dict) and cat_match_res.get("wrong_cat"):
        suspected_causes.append(
            {
                "confidence": "high",
                "source": "微信类目错放检测(category/classify)",
                "field": "cats",
                "detail": f"当前类目 {leaf_cat_id} 疑似类目错放",
                "suggestion": "请核对推荐类目后更换正确叶子类目重新发布",
            }
        )
        _add_action("核对推荐类目并更换正确的叶子类目")

    if isinstance(precheck_res, dict) and precheck_res.get("ok") and not precheck_res.get("all_pass", True):
        reasons_txt = "；".join(str(x) for x in (precheck_res.get("fail_reasons") or [])) or "发品前校验未通过"
        suspected_causes.append(
            {
                "confidence": "high",
                "source": "微信发品前校验(categoryprecheck)",
                "field": "shop/category",
                "detail": reasons_txt,
                "suggestion": "请先在微信小店后台处理店铺权限、运费险或保证金问题",
            }
        )
        _add_action("处理店铺类目权限、运费险或保证金要求")

    # 3. 受限场景
    if isinstance(restricted_res, dict) and restricted_res.get("ok"):
        for item in restricted_res.get("items") or []:
            scenes = item.get("restricted_scenes") or []
            if scenes:
                desc = "、".join(f"{s.get('scene_name')}({s.get('source_name')})" for s in scenes)
                suspected_causes.append(
                    {
                        "confidence": "high",
                        "source": "微信受限场景查询(getproductrestrictedinfo)",
                        "field": "restricted_scenes",
                        "detail": f"商品存在经营受限：{desc}",
                        "suggestion": "请排查同款重复铺货、隐藏图片或试运营类目限制",
                    }
                )
                _add_action("排查商品经营受限原因（如同款重复或图片规范）")

    # 4. 合规质检告警（无品牌商标词、3C 充电头、极限词等）
    for issue in compliance_report.issues:
        suspected_causes.append(
            {
                "confidence": "medium" if issue.severity == "WARN" else "high",
                "source": f"合规质检({issue.rule})",
                "field": issue.field,
                "detail": f"命中「{issue.matched}」",
                "suggestion": issue.suggestion,
            }
        )
        _add_action(issue.suggestion)

    # 5. info_score.sub_score_list 质量评分建议
    info_score = detail.get("info_score") if isinstance(detail.get("info_score"), dict) else {}
    for sub in info_score.get("sub_score_list") or []:
        if isinstance(sub, dict) and (sub.get("audit_remark") or sub.get("field_name")):
            remark = str(sub.get("audit_remark") or "").strip()
            fname = str(sub.get("field_name") or sub.get("busi_data_field_api") or "").strip()
            if remark:
                suspected_causes.append(
                    {
                        "confidence": "medium",
                        "source": "微信商品质量分(info_score)",
                        "field": fname,
                        "detail": remark,
                        "suggestion": f"按平台建议优化字段 {fname}：{remark}",
                    }
                )
                _add_action(f"优化 {fname}：{remark}")

    # 6. 类目资质提示（尤其是未传资质文件时）
    qua_list = (cat_rule_res.get("product_qua_list") if isinstance(cat_rule_res, dict) else None) or []
    uploaded_qua = {
        str(q.get("qua_id") or "")
        for q in (detail.get("product_qua_infos") or [])
        if isinstance(q, dict) and (q.get("qua_url") or [])
    }
    missing_mandatory_quas: list[str] = []
    optional_quas: list[str] = []
    for q in qua_list:
        if not isinstance(q, dict):
            continue
        qid = str(q.get("qua_id") or "")
        qname = str(q.get("name") or qid)
        if qid and qid not in uploaded_qua:
            if q.get("mandatory"):
                missing_mandatory_quas.append(f"{qname}({qid})")
            elif any(k in qname for k in ("CCC", "无线电", "质检")):
                optional_quas.append(f"{qname}({qid})")

    if missing_mandatory_quas:
        suspected_causes.append(
            {
                "confidence": "high",
                "source": "类目必填资质检查",
                "field": "product_qua_infos",
                "detail": f"缺少类目必填资质：{', '.join(missing_mandatory_quas)}",
                "suggestion": "请在微信小店后台或接口补齐类目必填资质证明文件",
            }
        )
        _add_action(f"补齐类目必填资质：{', '.join(missing_mandatory_quas)}")
    elif optional_quas and edit_status == 3:
        suspected_causes.append(
            {
                "confidence": "low",
                "source": "类目条件资质提示",
                "field": "product_qua_infos",
                "detail": f"类目包含以下条件性资质且当前未上传：{', '.join(optional_quas)}",
                "suggestion": "若商品涉及对应国家强制认证（如 3C 充电头或无线电核准），需上传资质或移除相关搭售配件描述",
            }
        )

    if not recommended_actions and edit_status == 3:
        _add_action("使用 staff_update_product 清理疑似敏感词/规范首图后重新提交审核，并确认微信回调地址已更新。")

    return {
        "ok": True,
        "product_id": pid,
        "title": title,
        "status": detail.get("status"),
        "sale_status": detail.get("sale_status"),
        "edit_status": edit_status,
        "edit_status_text": detail.get("edit_status_text", ""),
        "cat_id": leaf_cat_id,
        "brand_id": brand_id,
        "head_imgs_count": len(head_imgs),
        "webhook_health": {
            "last_webhook_ts": last_webhook_ts,
            "last_webhook_event": last_webhook_event,
            "webhook_warning": webhook_warning,
        },
        "audit_history": audit_history,
        "restricted_info": restricted_res,
        "category_precheck": precheck_res,
        "category_match": cat_match_res,
        "compliance_report": compliance_report.to_dict(),
        "suspected_causes": suspected_causes,
        "recommended_actions": recommended_actions,
    }
