from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ComplianceIssue:
    severity: Literal["BLOCK", "WARN"]
    field: str
    rule: str
    matched: str
    suggestion: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "field": self.field,
            "rule": self.rule,
            "matched": self.matched,
            "suggestion": self.suggestion,
        }


@dataclass
class ComplianceReport:
    ok: bool
    blocked: bool
    issues: list[ComplianceIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "blocked": self.blocked,
            "block_count": sum(1 for i in self.issues if i.severity == "BLOCK"),
            "warn_count": sum(1 for i in self.issues if i.severity == "WARN"),
            "issues": [i.to_dict() for i in self.issues],
        }


class ProductComplianceChecker:
    """
    发品/改品前置确定性合规质检器（纯 Python，0 LLM Token）：
    1. 拦截站外引流与私下交易词（微信小店严禁引导站外成交/好评返现）
    2. 拦截普通商品医疗疗效与虚假承诺宣称
    3. 拦截《广告法》绝对化极限词，并对软性夸大词给出 WARN 提示
    4. 校验标题长度与 SKU 售价/库存基本结构合法性
    """

    BLOCK_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
        (
            "站外引流/私下交易违禁词",
            (
                "加微信",
                "私聊微信",
                "加v",
                "加vx",
                "vx:",
                "v信",
                "微信号",
                "扫码加我",
                "支付宝转账",
                "私下转账",
                "站外下单",
                "线下付款",
                "返现好评",
                "好评返现",
            ),
            "删除站外联系方式、私下转账或好评返现引导，所有交易与售后均引导在微信小店内完成",
        ),
        (
            "医疗疗效/虚假功效宣称",
            (
                "包治百病",
                "根治",
                "抗癌",
                "防癌",
                "药到病除",
                "医疗级疗效",
                "替代药物",
                "100%有效",
                "永久有效",
                "无效退款保证",
            ),
            "普通商品严禁出现医疗治疗或绝对化效果承诺，请改为客观材质、工艺或适用场景描述",
        ),
        (
            "广告法绝对化极限词",
            (
                "全网最低",
                "全网第一",
                "销量第一",
                "第一品牌",
                "国家级",
                "世界级",
                "最高级",
                "史上最强",
                "唯一官方",
                "顶级品质",
                "极品",
                "绝对安全",
                "最便宜",
            ),
            "替换为客观可核验表述（如「精选材质」「热销款」「高性价比」「官方直营」）",
        ),
    )

    WARN_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
        (
            "软性夸大营销词提醒",
            (
                "最优",
                "最强",
                "独家",
                "首创",
                "秒杀全网",
                "天花板",
                "闭眼冲",
            ),
            "建议弱化主观绝对形容词，避免审核人工抽检驳回（如改为「优选」「人气推荐」「实用款」）",
        ),
    )

    @staticmethod
    def _normalize(text: str) -> str:
        return unicodedata.normalize("NFKC", text or "").lower()

    @classmethod
    def _scan_text(cls, field_name: str, text: str) -> list[ComplianceIssue]:
        if not text:
            return []
        norm = cls._normalize(text)
        issues: list[ComplianceIssue] = []
        seen: set[tuple[str, str, str]] = set()

        for rule_name, keywords, suggestion in cls.BLOCK_RULES:
            for kw in keywords:
                if kw in norm:
                    key = ("BLOCK", field_name, kw)
                    if key not in seen:
                        seen.add(key)
                        issues.append(
                            ComplianceIssue(
                                severity="BLOCK",
                                field=field_name,
                                rule=rule_name,
                                matched=kw,
                                suggestion=suggestion,
                            )
                        )

        for rule_name, keywords, suggestion in cls.WARN_RULES:
            for kw in keywords:
                if kw in norm:
                    key = ("WARN", field_name, kw)
                    if key not in seen:
                        seen.add(key)
                        issues.append(
                            ComplianceIssue(
                                severity="WARN",
                                field=field_name,
                                rule=rule_name,
                                matched=kw,
                                suggestion=suggestion,
                            )
                        )
        return issues

    @classmethod
    def check_product(
        cls,
        *,
        title: str = "",
        short_title: str = "",
        desc_text: str = "",
        aftersale_desc: str = "",
        attrs: dict[str, Any] | list[dict[str, Any]] | None = None,
        skus: list[dict[str, Any]] | None = None,
        require_title: bool = False,
    ) -> ComplianceReport:
        issues: list[ComplianceIssue] = []

        t_clean = (title or "").strip()
        if require_title and len(t_clean) < 2:
            issues.append(
                ComplianceIssue(
                    severity="BLOCK",
                    field="title",
                    rule="标题长度不合法",
                    matched=t_clean or "(空)",
                    suggestion="商品标题至少需要 2 个字符（最多 60 字）",
                )
            )
        elif t_clean and (len(t_clean) < 2 or len(t_clean) > 60):
            issues.append(
                ComplianceIssue(
                    severity="BLOCK",
                    field="title",
                    rule="标题长度越界",
                    matched=f"len={len(t_clean)}",
                    suggestion="商品标题长度需控制在 2~60 字之间",
                )
            )

        st_clean = (short_title or "").strip()
        if st_clean and len(st_clean) > 20:
            issues.append(
                ComplianceIssue(
                    severity="BLOCK",
                    field="short_title",
                    rule="短标题长度越界",
                    matched=f"len={len(st_clean)}",
                    suggestion="短标题长度需控制在 20 字以内",
                )
            )

        issues.extend(cls._scan_text("title", t_clean))
        issues.extend(cls._scan_text("short_title", st_clean))
        issues.extend(cls._scan_text("desc_text", (desc_text or "").strip()))
        issues.extend(cls._scan_text("aftersale_desc", (aftersale_desc or "").strip()))

        if isinstance(attrs, dict):
            for k, v in attrs.items():
                issues.extend(cls._scan_text(f"attrs.{k}", str(v or "")))
        elif isinstance(attrs, list):
            for item in attrs:
                if isinstance(item, dict):
                    k = str(item.get("attr_key") or item.get("name") or "attr")
                    v = str(item.get("attr_value") or item.get("value") or "")
                    issues.extend(cls._scan_text(f"attrs.{k}", v))

        if isinstance(skus, list):
            for idx, sku in enumerate(skus):
                if not isinstance(sku, dict):
                    continue
                if "sale_price_yuan" in sku and sku["sale_price_yuan"] is not None:
                    try:
                        if float(sku["sale_price_yuan"]) <= 0:
                            issues.append(
                                ComplianceIssue(
                                    severity="BLOCK",
                                    field=f"skus[{idx}].sale_price_yuan",
                                    rule="SKU 售价不合法",
                                    matched=str(sku["sale_price_yuan"]),
                                    suggestion="SKU 售价必须大于 0",
                                )
                            )
                    except (TypeError, ValueError):
                        pass
                elif "sale_price" in sku and sku["sale_price"] is not None:
                    try:
                        if int(sku["sale_price"]) <= 0:
                            issues.append(
                                ComplianceIssue(
                                    severity="BLOCK",
                                    field=f"skus[{idx}].sale_price",
                                    rule="SKU 售价不合法",
                                    matched=str(sku["sale_price"]),
                                    suggestion="SKU 售价（分）必须大于 0",
                                )
                            )
                    except (TypeError, ValueError):
                        pass

                if "stock_num" in sku and sku["stock_num"] is not None:
                    try:
                        if int(sku["stock_num"]) < 0:
                            issues.append(
                                ComplianceIssue(
                                    severity="BLOCK",
                                    field=f"skus[{idx}].stock_num",
                                    rule="SKU 库存不合法",
                                    matched=str(sku["stock_num"]),
                                    suggestion="SKU 库存不能为负数",
                                )
                            )
                    except (TypeError, ValueError):
                        pass

                for a in sku.get("sku_attrs") or []:
                    if isinstance(a, dict):
                        issues.extend(
                            cls._scan_text(
                                f"skus[{idx}].{a.get('attr_key', 'spec')}",
                                str(a.get("attr_value") or ""),
                            )
                        )
                if sku.get("spec_value"):
                    issues.extend(cls._scan_text(f"skus[{idx}].spec_value", str(sku["spec_value"])))

        blocked = any(i.severity == "BLOCK" for i in issues)
        return ComplianceReport(ok=not blocked, blocked=blocked, issues=issues)

    @classmethod
    def suggest_audit_reject_fix(cls, reason: str) -> str:
        norm = cls._normalize(reason)
        if any(k in norm for k in ("极限", "违禁", "夸大", "广告法", "虚假宣传", "疗效")):
            return "清理标题/详情中的绝对化极限词或功效承诺，改为客观参数描述后重新提交。"
        if any(k in norm for k in ("图片", "水印", "二维码", "牛皮癣", "模糊", "文字过多", "logo")):
            return "更换无水印、无二维码及牛皮癣促销贴字的清晰商品实拍/白底主图。"
        if any(k in norm for k in ("类目", "错放", "属性")):
            return "核对商品所属叶子类目与必填属性枚举值，必要时调整正确类目后再提审。"
        if any(k in norm for k in ("品牌", "授权", "商标")):
            return "无品牌授权时请统一选择无品牌（brand_id=2100000000），并去掉标题中的未授权品牌词。"
        if any(k in norm for k in ("价格", "低价", "虚高", "邮费")):
            return "检查 SKU 售价与运费模板设置是否合理，避免异常低价引流或高邮费。"
        if any(k in norm for k in ("3c", "资质", "ccc", "合格证", "许可")):
            return "按类目要求补齐 3C/行业资质证号及清晰证明材料照片后重新送审。"
        return "请对照驳回原因修改标题、主图或类目属性后重新提交审核。"
