from __future__ import annotations

import re
from typing import Any

_SEP_ROW_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_INLINE_TOKEN_RE = re.compile(
    r"(\*\*[^*\n]+\*\*|`[^`\n]+`|\[[^\]\n]+\]\(https?://[^\s)]+\))"
)
_RICH_HINT_RE = re.compile(
    r"(\*\*[^*\n]+\*\*|^\s*#{1,6}\s+|\[[^\]\n]+\]\(https?://|`[^`\n]+`)",
    flags=re.MULTILINE,
)


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def parse_markdown_segments(md: str) -> list[dict[str, Any]]:
    """将 Markdown 文本切分为顺序 text 与 GFM table 片段。"""
    lines = (md or "").splitlines()
    segments: list[dict[str, Any]] = []
    text_buf: list[str] = []
    i = 0

    def flush_text() -> None:
        nonlocal text_buf
        joined = "\n".join(text_buf).strip()
        if joined:
            segments.append({"type": "text", "content": joined})
        text_buf = []

    while i < len(lines):
        line = lines[i]
        if (
            i + 1 < len(lines)
            and "|" in line
            and _SEP_ROW_RE.match(lines[i + 1])
        ):
            headers = _split_table_row(line)
            if len(headers) >= 2:
                flush_text()
                rows: list[list[str]] = []
                i += 2
                while i < len(lines) and "|" in lines[i] and lines[i].strip():
                    row_cells = _split_table_row(lines[i])
                    if any(cell != "" for cell in row_cells):
                        rows.append(row_cells)
                    i += 1
                segments.append({"type": "table", "headers": headers, "rows": rows})
                continue
        text_buf.append(line)
        i += 1

    flush_text()
    return segments


def strip_markdown_to_plain(md: str) -> str:
    """飞书富文本/卡片发送失败时的干净纯文本降级渲染。"""
    if not md:
        return ""
    lines = []
    for raw in md.splitlines():
        if _SEP_ROW_RE.match(raw):
            continue
        if raw.strip().startswith("|") and raw.strip().endswith("|"):
            cells = [c.strip() for c in _split_table_row(raw) if c.strip()]
            lines.append(" ｜ ".join(cells))
            continue
        cleaned = re.sub(r"^\s*#{1,6}\s+", "", raw)
        cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
        cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
        cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", r"\1 (\2)", cleaned)
        lines.append(cleaned)
    return "\n".join(lines).strip()


def _inline_to_post_elements(line: str, *, bold_all: bool = False) -> list[dict[str, Any]]:
    """将单行文本转为飞书 post 富文本元素数组（消除裸 ** / ` / [a](b)）。"""
    elements: list[dict[str, Any]] = []
    pos = 0
    for m in _INLINE_TOKEN_RE.finditer(line):
        if m.start() > pos:
            plain = line[pos : m.start()]
            elem: dict[str, Any] = {"tag": "text", "text": plain}
            if bold_all:
                elem["style"] = ["bold"]
            elements.append(elem)

        token = m.group(0)
        if token.startswith("**") and token.endswith("**"):
            elements.append({"tag": "text", "text": token[2:-2], "style": ["bold"]})
        elif token.startswith("`") and token.endswith("`"):
            elements.append({"tag": "text", "text": token[1:-1]})
        elif token.startswith("["):
            lm = re.match(r"^\[([^\]]+)\]\((https?://[^\s)]+)\)$", token)
            if lm:
                elements.append({"tag": "a", "text": lm.group(1), "href": lm.group(2)})
            else:
                elements.append({"tag": "text", "text": token})
        pos = m.end()

    if pos < len(line):
        tail = line[pos:]
        elem = {"tag": "text", "text": tail}
        if bold_all:
            elem["style"] = ["bold"]
        elements.append(elem)

    if not elements:
        elements.append({"tag": "text", "text": ""})
    return elements


def markdown_to_feishu_post(md: str, *, title: str = "") -> dict[str, Any]:
    """将无表格 Markdown 转为飞书原生 post 富文本消息（零裸 Markdown 符号）。"""
    paragraphs: list[list[dict[str, Any]]] = []
    for raw in (md or "").splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        hm = re.match(r"^\s*#{1,6}\s+(.+)$", line)
        if hm:
            paragraphs.append(_inline_to_post_elements(hm.group(1).strip(), bold_all=True))
            continue
        if re.match(r"^\s*[-*]\s+", line):
            line = "• " + re.sub(r"^\s*[-*]\s+", "", line)
        paragraphs.append(_inline_to_post_elements(line))

    if not paragraphs:
        paragraphs = [[{"tag": "text", "text": strip_markdown_to_plain(md)}]]

    return {
        "zh_cn": {
            "title": title,
            "content": paragraphs,
        }
    }


def _clean_cell_text(val: str) -> str:
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", str(val or "").strip())
    s = re.sub(r"`([^`]+)`", r"\1", s)
    return s


def build_card_v2_with_tables(
    md: str,
    *,
    title: str = "",
    template: str = "blue",
) -> dict[str, Any]:
    """
    生成飞书 Card JSON 2.0（schema: "2.0"）：
    自动将 Markdown 管道表格转换为飞书原生 `tag: "table"` 组件。
    """
    segments = parse_markdown_segments(md)
    elements: list[dict[str, Any]] = []

    for seg in segments:
        if seg["type"] == "text":
            # Card 2.0 markdown 兼容加粗/列表/换行，但将 ### 标题转为加粗行更稳妥
            body_lines = []
            for ln in str(seg["content"]).splitlines():
                hm = re.match(r"^\s*#{1,6}\s+(.+)$", ln)
                if hm:
                    body_lines.append(f"**{hm.group(1).strip()}**")
                else:
                    body_lines.append(ln)
            elements.append({"tag": "markdown", "content": "\n".join(body_lines)})
        elif seg["type"] == "table":
            headers = [_clean_cell_text(h) or f"列{i + 1}" for i, h in enumerate(seg["headers"])]
            cols = [
                {
                    "name": f"c{i}",
                    "display_name": h,
                    "data_type": "text",
                    "width": "auto",
                }
                for i, h in enumerate(headers)
            ]
            rows = []
            for r in seg["rows"][:50]:
                row_obj = {
                    f"c{i}": _clean_cell_text(r[i] if i < len(r) else "")
                    for i in range(len(headers))
                }
                rows.append(row_obj)
            elements.append(
                {
                    "tag": "table",
                    "page_size": 10,
                    "row_height": "low",
                    "header_style": {
                        "text_align": "left",
                        "bold": True,
                        "background_style": "grey",
                    },
                    "columns": cols,
                    "rows": rows,
                }
            )

    if not elements:
        elements = [{"tag": "markdown", "content": md or ""}]

    card: dict[str, Any] = {
        "schema": "2.0",
        "config": {"wide_screen_mode": True},
        "body": {"elements": elements},
    }
    if title:
        card["header"] = {
            "title": {"tag": "plain_text", "content": title},
            "template": template,
        }
    return card


def build_feishu_reply_payload(
    md: str,
    *,
    force_card_title: str = "",
    template: str = "blue",
) -> tuple[str, dict[str, Any]]:
    """
    智能选择最适合飞书客户端阅读的消息类型（彻底消除裸 Markdown）：
    - 含 Markdown 表格或显式 force_card_title -> ("interactive", Card JSON 2.0)
    - 含粗体/标题/代码/链接/多行列表 -> ("post", 飞书富文本)
    - 其余简单对话 -> ("text", 纯文本)
    """
    text = (md or "").strip()
    if not text:
        return "text", {"text": "已处理完成。"}

    segments = parse_markdown_segments(text)
    has_table = any(s["type"] == "table" for s in segments)
    if has_table or force_card_title:
        return "interactive", build_card_v2_with_tables(text, title=force_card_title, template=template)

    if _RICH_HINT_RE.search(text) or re.search(r"^\s*[-*]\s+", text, flags=re.MULTILINE):
        return "post", markdown_to_feishu_post(text)

    return "text", {"text": text}
