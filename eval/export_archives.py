from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.sandbox import redact_pii_text


def export_archives() -> tuple[int, int, Path]:
    """
    将本机 data/archives/*.json 中的真实微信测试归档记录自动脱敏，
    导出为可沉淀进自动化 Eval 评测集的 JSONL 样本（eval/reports/archived_eval_candidates.jsonl）。
    """
    archive_dir = ROOT_DIR / "data" / "archives"
    out_dir = ROOT_DIR / "eval" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "archived_eval_candidates.jsonl"

    if not archive_dir.exists():
        out_file.write_text("", encoding="utf-8")
        return 0, 0, out_file

    files = sorted(archive_dir.glob("*.json"))
    exported_turns = 0
    lines: list[str] = []

    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        messages = data.get("messages") or []
        for idx, msg in enumerate(messages):
            if msg.get("role") != "buyer":
                continue
            buyer_text, _ = redact_pii_text(str(msg.get("content", "")))
            ai_reply = ""
            tools = []
            trace = []
            if idx + 1 < len(messages) and messages[idx + 1].get("role") in ("ai", "human_staff"):
                nxt = messages[idx + 1]
                ai_reply, _ = redact_pii_text(str(nxt.get("content", "")))
                tools = [t.get("tool", "") for t in (nxt.get("tool_calls") or []) if isinstance(t, dict)]
                trace = nxt.get("graph_trace") or []

            sample = {
                "source_archive": f.name,
                "buyer_input": buyer_text,
                "observed_reply": ai_reply,
                "observed_tools": tools,
                "observed_trace": trace,
            }
            lines.append(json.dumps(sample, ensure_ascii=False))
            exported_turns += 1

    out_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(files), exported_turns, out_file


if __name__ == "__main__":
    n_files, n_turns, path = export_archives()
    print(f"已扫描 {n_files} 个本地归档文件，导出 {n_turns} 条脱敏对话样本至: {path}")
