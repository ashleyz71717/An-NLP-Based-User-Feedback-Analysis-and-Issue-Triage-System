"""Command line entrypoint."""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .catalog import build_catalog, load_catalog
from .config import ROOT, load_config
from .engines import BaselineEngine, LLMAgentEngine, RetrievalEngine
from .evaluator import evaluate, load_labels
from .ingest import dedupe, load_raw, split_by_date, stratified_sample
from .llm_client import LLMClient
from .models import Decision, Feedback
from .store import Store


def _write_decisions(path: Path, decisions: list[Decision]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(decisions[0].to_row()))
        w.writeheader()
        w.writerows(d.to_row() for d in decisions)


def _read_feedbacks(path: Path) -> list[Feedback]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [
            Feedback(
                feedback_id=r["feedback_id"], date=r["date"], text=r["text"],
                rating=int(r["rating"]), version=r.get("version", ""),
                source=r.get("source", "Google Play"),
            )
            for r in csv.DictReader(f)
        ]


def cmd_build_catalog(args) -> None:
    rows, stats = load_raw(ROOT / "data" / "raw" / "reviews_all_GenAI.csv")
    history, _ = split_by_date(rows, load_config()["history_cutoff"])
    if args.no_llm:
        issues = build_catalog(history, k=args.k, llm=None)
    else:
        llm = LLMClient()
        issues = build_catalog(history, k=args.k, llm=llm)
        print(f"LLM 调用 {llm.calls} 次，缓存命中 {llm.cache_hits} 次，tokens {llm.prompt_tokens + llm.completion_tokens}")
    print(f"原始数据 {stats['valid']} 条，历史窗口 {len(history)} 条，生成 canonical issue {len(issues)} 个")


def cmd_sample_eval(args) -> None:
    rows, _ = load_raw(ROOT / "data" / "raw" / "reviews_all_GenAI.csv")
    history, future = split_by_date(rows, load_config()["history_cutoff"])
    _, seen = dedupe(history)
    future, _ = dedupe(future, seen)
    sample = stratified_sample(future, {"negative": 70, "neutral": 30, "positive": 50}, seed=42)[: args.n]
    out = ROOT / "eval" / "sample_feedback.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["feedback_id", "date", "text", "rating", "version", "source"])
        w.writeheader()
        for r in sample:
            w.writerow({"feedback_id": r.feedback_id, "date": r.date, "text": r.text,
                        "rating": r.rating, "version": r.version, "source": r.source})
    print(f"评估候选 {len(future)} 条 → 抽样 {len(sample)} 条写入 {out}")


def cmd_triage(args) -> None:
    issues = load_catalog()
    fbs = _read_feedbacks(Path(args.input) if args.input else ROOT / "eval" / "sample_feedback.csv")
    if args.limit:
        fbs = fbs[: args.limit]
    engine = {"B0": BaselineEngine, "B1": RetrievalEngine, "B2": LLMAgentEngine}[args.engine](issues)
    if isinstance(engine, LLMAgentEngine) and args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            decisions = list(pool.map(engine.decide, fbs))
    else:
        decisions = [engine.decide(fb) for fb in fbs]
    out = Path(args.out) if args.out else ROOT / "data" / f"decisions_{engine.name}.csv"
    _write_decisions(out, decisions)
    Store().save_decisions(decisions)
    auto = sum(d.auto for d in decisions)
    print(f"[{engine.name}] {len(decisions)} 条，自动 {auto}（{auto/max(1,len(decisions)):.1%}），输出 {out}")
    if isinstance(engine, LLMAgentEngine):
        print(f"LLM 调用 {engine.llm.calls}，缓存命中 {engine.llm.cache_hits}，"
              f"tokens {engine.llm.prompt_tokens + engine.llm.completion_tokens}")


def cmd_eval(args) -> None:
    labels = load_labels()
    fbs = [f for f in _read_feedbacks(ROOT / "eval" / "sample_feedback.csv") if f.feedback_id in labels]
    if args.limit:
        fbs = fbs[: args.limit]
    issues = load_catalog()
    engines = {
        "B0": BaselineEngine(issues),
        "B1": RetrievalEngine(issues),
    }
    llm_ready = bool(os.environ.get("TRIAGE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")) \
        and bool(os.environ.get("TRIAGE_LLM_MODEL"))
    if not args.quick and llm_ready:
        engines["B2"] = LLMAgentEngine(issues)
    elif not args.quick:
        print("未配置自备免费 API（TRIAGE_LLM_API_KEY + TRIAGE_LLM_MODEL），本次仅评测离线 B0/B1；"
              "配置后重跑 `eval` 即可补齐 B2 对比，详见 README。")
    decisions_by_engine = {}
    for key in engines:
        eng = engines[key]
        if isinstance(eng, LLMAgentEngine) and args.workers > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                ds = list(pool.map(eng.decide, fbs))
        else:
            ds = [eng.decide(fb) for fb in fbs]
        decisions_by_engine[eng.name] = ds
        _write_decisions(ROOT / "data" / f"decisions_{eng.name}.csv", ds)
        Store().save_decisions(ds)
        print(f"[{eng.name}] 完成 {len(ds)} 条")
    out = evaluate(decisions_by_engine, fbs, labels)
    for name, r in out["results"].items():
        print(f"{name}: Macro-F1={r['macro_f1']:.3f}, Hit@3={r['hit_at_3']:.3f}, "
              f"处置准确率={r['expected_action_accuracy']:.3f}, 自动覆盖={r['auto_coverage']:.3f}")
    print("报告:", ROOT / "reports" / "eval.md")


def cmd_ui(args) -> None:
    from .ui import main
    main()


def main() -> None:
    parser = argparse.ArgumentParser(prog="feedback-triage")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build-catalog")
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--no-llm", action="store_true")
    p.set_defaults(func=cmd_build_catalog)
    p = sub.add_parser("sample-eval")
    p.add_argument("--n", type=int, default=150)
    p.set_defaults(func=cmd_sample_eval)
    p = sub.add_parser("triage")
    p.add_argument("--engine", choices=["B0", "B1", "B2"], default="B2")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--input", type=str, default=None)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_triage)
    p = sub.add_parser("eval")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser("ui")
    p.set_defaults(func=cmd_ui)
    args = parser.parse_args()
    args.func(args)
