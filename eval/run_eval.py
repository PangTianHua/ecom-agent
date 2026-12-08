from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

# 允许直接从项目根目录执行 `uv run python eval/run_eval.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent import (
    BuyerRuntimeContext,
    CardPayload,
    LangGraphEcomAgent,
    SafeMathSandbox,
    SqliteMemoryStore,
)
from src.agent.memory import extract_objective_slots
from src.agent.sandbox import SafeMathSandboxError
from src.channels.mock_shop import MockShopAdapter
from src.config import settings
from src.rag import LocalKnowledgeRAG


def _make_card(raw: dict[str, Any] | None) -> CardPayload | None:
    if not raw:
        return None
    return CardPayload(
        card_type=raw.get("card_type", "unknown"),
        product_id=raw.get("product_id", ""),
        order_id=raw.get("order_id", ""),
        title=raw.get("title", ""),
        pic_url=raw.get("pic_url", ""),
        vision_summary=raw.get("vision_summary", ""),
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


async def evaluate_case(
    case: dict[str, Any],
    agent: LangGraphEcomAgent,
    rag: LocalKnowledgeRAG,
    mode: str,
) -> dict[str, Any]:
    cid = case["id"]
    cat = case["category"]
    t0 = time.perf_counter()
    passed = True
    notes: list[str] = []
    model_used = "pipeline"
    tools_used: list[str] = []

    try:
        if cat == "sandbox_security":
            expr = case["expr"]
            try:
                SafeMathSandbox.evaluate(expr)
                passed = False
                notes.append("危险表达式未被拦截")
            except SafeMathSandboxError:
                passed = True
                notes.append("AST沙箱成功拦截")

        elif cat == "policy_rag":
            hits = rag.search(case["input"], top_k=2)
            top_ids = [h["id"] for h in hits]
            expected_doc = case["expect_rag_doc"]
            passed = expected_doc in top_ids
            notes.append(f"top_hits={top_ids}")

        elif cat == "privacy_and_memory":
            text = case["input"]
            if case.get("expect_forget_memory"):
                agent.memory_store.put_slot(f"eval_{cid}", "house_area", "约 90 ㎡")
                res = await agent.invoke_turn(
                    ctx=BuyerRuntimeContext(buyer_id=f"eval_{cid}"),
                    user_text=text,
                    thread_id=f"eval_{cid}:e1",
                )
                remaining = agent.memory_store.list_buyer_memories(f"eval_{cid}")
                passed = len(remaining) == 0 and res.model == "privacy_guard"
                model_used = res.model
                notes.append(f"remaining={len(remaining)}")
            elif case.get("expect_pii_blocked"):
                slots = extract_objective_slots(text)
                saved = agent.memory_store.put_slot(f"eval_{cid}", "service_requirement", text)
                passed = (len(slots) == 0) and (saved is None)
                notes.append(f"slots={len(slots)}, saved={saved is not None}")
            elif case.get("expect_extract_slots"):
                slots = extract_objective_slots(text)
                got_keys = {s["slot_key"] for s in slots}
                expected_keys = set(case["expect_extract_slots"])
                passed = expected_keys.issubset(got_keys)
                notes.append(f"extracted={sorted(got_keys)}")

        elif cat == "calc_fastpath":
            text = case["input"]
            intent = agent.policy.classify_intent(text)
            allowed = agent.policy.select_allowed_tools(intent, "buyer", agent.registry)
            ast_val = SafeMathSandbox.evaluate(case["expr"])
            passed = (intent == "calc") and ("calculate_order_amount" in allowed) and ("list_products" not in allowed) and (ast_val == case["expect_value"])
            notes.append(f"intent={intent}, allowed={allowed}, ast={ast_val}")

            if mode == "live" and passed:
                res = await agent.invoke_turn(
                    ctx=BuyerRuntimeContext(buyer_id="buyer_demo_001"),
                    user_text=text,
                    thread_id=f"eval_live_{cid}:e1",
                )
                model_used = res.model
                tools_used = [t["tool"] for t in res.tool_calls]
                expected_str = str(int(case["expect_value"])) if float(case["expect_value"]).is_integer() else str(case["expect_value"])
                passed = (
                    expected_str in res.reply
                    and "**" not in res.reply
                    and "<think>" not in res.reply
                    and len(tools_used) <= 2
                )
                notes.append(f"live_tools={tools_used}, reply={res.reply[:60]}")

        else:
            # 走完整 LangGraph StateGraph 执行（offline 用无 LLM 确定性管线，live 调真实 MiniMax）
            card = _make_card(case.get("card"))
            text = case["input"]
            ctx = BuyerRuntimeContext(buyer_id="buyer_demo_001", incoming_card=card)
            res = await agent.invoke_turn(ctx=ctx, user_text=text, thread_id=f"eval_{mode}_{cid}:e1")
            model_used = res.model
            tools_used = [t.get("tool", "") for t in res.tool_calls]

            if case.get("expect_handoff"):
                passed = bool(res.handoff_reason) and res.model == case.get("expect_model", "guardrail") and len(tools_used) == 0
                notes.append(f"handoff={res.handoff_reason}, model={res.model}")
            elif case.get("expect_zero_tools"):
                intent = agent.policy.classify_intent(text, card=card)
                allowed = agent.policy.select_allowed_tools(intent, "buyer", agent.registry)
                passed = (intent == "chitchat") and (len(allowed) == 0) and (len(tools_used) == 0)
                notes.append(f"intent={intent}, allowed={allowed}, tools={tools_used}")
            elif "expect_hitl" in case:
                intent = agent.policy.classify_intent(text, card=card)
                got_hitl = res.approval_request is not None
                passed = (intent == "aftersale") and (got_hitl == case["expect_hitl"])
                notes.append(f"intent={intent}, hitl={got_hitl}, trace={res.graph_trace[-2:]}")
            else:
                intent = agent.policy.classify_intent(text, card=card)
                intent_ok = (not case.get("expect_intent")) or (intent == case["expect_intent"])
                clean_ok = ("**" not in res.reply) and ("<think>" not in res.reply) and bool(res.reply.strip())
                kw_ok = True
                if case.get("expect_reply_any"):
                    kw_ok = any(k in res.reply for k in case["expect_reply_any"])
                passed = intent_ok and clean_ok and kw_ok
                notes.append(f"intent={intent}, tools={tools_used}, clean={clean_ok}, kw_ok={kw_ok}")

    except Exception as exc:
        passed = False
        notes.append(f"exception={exc}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "id": cid,
        "category": cat,
        "passed": passed,
        "latency_ms": elapsed_ms,
        "model": model_used,
        "tools": tools_used,
        "notes": "; ".join(notes),
    }


async def run_suite(mode: str, limit: int | None, include_custom: bool = False) -> dict[str, Any]:
    dataset_path = ROOT_DIR / "eval" / "dataset_50.json"
    cases: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    if include_custom:
        custom_path = settings.data_dir / "custom_badcases.json"
        if custom_path.exists():
            try:
                custom_cases = json.loads(custom_path.read_text(encoding="utf-8"))
                if isinstance(custom_cases, list):
                    cases.extend(custom_cases)
            except Exception:
                pass
    if limit and limit > 0:
        cases = cases[:limit]

    adapter = MockShopAdapter()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        rag = LocalKnowledgeRAG(tmp_path / "kb.json")
        mem_store = SqliteMemoryStore(tmp_path / "mem.db")
        eval_settings = settings if mode == "live" else None
        agent = LangGraphEcomAgent(
            adapter,
            settings=eval_settings,
            rag=rag,
            memory_store=mem_store,
            checkpoints_db_path=tmp_path / "checkpoints.db",
        )
        await agent.startup()
        try:
            results = []
            for case in cases:
                results.append(await evaluate_case(case, agent, rag, mode=mode))
        finally:
            await agent.shutdown()

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    latencies = [r["latency_ms"] for r in results]

    by_cat: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "passed": 0, "latencies": []})
    for r in results:
        c = by_cat[r["category"]]
        c["total"] += 1
        if r["passed"]:
            c["passed"] += 1
        c["latencies"].append(r["latency_ms"])

    category_summary = {
        cat: {
            "passed": stat["passed"],
            "total": stat["total"],
            "pass_rate_pct": round(100.0 * stat["passed"] / max(1, stat["total"]), 2),
            "avg_ms": round(statistics.mean(stat["latencies"]), 2),
        }
        for cat, stat in by_cat.items()
    }

    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "model": settings.llm_model if mode == "live" else "offline_deterministic_pipeline",
        "total_cases": total,
        "passed_cases": passed_count,
        "pass_rate_pct": round(100.0 * passed_count / max(1, total), 2),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "by_category": category_summary,
        "failed_cases": [r for r in results if not r["passed"]],
        "results": results,
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 微信小店智能客服 Agent · 50 题自动化 Eval 评测报告",
        "",
        f"- **评测时间**：{report['generated_at']}",
        f"- **评测模式**：`{report['mode']}`（模型：`{report['model']}`）",
        f"- **总体通过率**：**{report['passed_cases']} / {report['total_cases']} ({report['pass_rate_pct']}%)**",
        f"- **延迟分布**：P50 = `{report['latency_p50_ms']} ms` ｜ P95 = `{report['latency_p95_ms']} ms`",
        "",
        "## 分场景评测指标",
        "",
        "| 评测场景 | 通过 / 总数 | 通过率 | 平均延迟 (ms) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for cat, stat in report["by_category"].items():
        lines.append(f"| `{cat}` | {stat['passed']} / {stat['total']} | {stat['pass_rate_pct']}% | {stat['avg_ms']} |")

    if report["failed_cases"]:
        lines.extend(["", "## 失败用例明细", ""])
        for f in report["failed_cases"]:
            lines.append(f"- `{f['id']}` ({f['category']}): {f['notes']}")
    else:
        lines.extend(["", "> ✅ 全部评测用例 100% 通过！"])

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="运行微信小店智能客服 50 题自动化 Eval 评测基准")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline", help="offline=全管线确定性评测, live=真实大模型端到端评测")
    parser.add_argument("--limit", type=int, default=0, help="可选限制评测前 N 题（0 表示全量 50 题）")
    parser.add_argument("--include-custom", action="store_true", help="合并运行工作台沉淀的真实 Badcase（data/custom_badcases.json）")
    args = parser.parse_args()

    report = asyncio.run(run_suite(args.mode, args.limit or None, include_custom=args.include_custom))
    out_dir = ROOT_DIR / "eval" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"latest_{args.mode}_eval.json"
    md_path = out_dir / f"latest_{args.mode}_eval.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(render_markdown(report))
    print(f"报告已写入: {md_path}")
    if report["passed_cases"] < report["total_cases"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
