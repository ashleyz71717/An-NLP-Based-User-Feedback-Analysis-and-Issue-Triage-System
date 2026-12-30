"""Unified evaluation harness with bootstrap confidence intervals."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .config import ROOT
from .models import Decision, Feedback

TYPES = ["bug", "feature_request", "question", "praise", "other"]


def load_labels(path: str | Path | None = None) -> dict[str, dict]:
    p = Path(path or ROOT / "eval" / "labels.csv")
    out = {}
    with p.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[row["feedback_id"]] = {
                "feedback_type": row["feedback_type"].strip(),
                "primary_issue_id": row["primary_issue_id"].strip(),
                "expected_action": row["expected_action"].strip(),
                "note": row.get("note", ""),
            }
    return out


def _boot(values: np.ndarray, metric, n: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values)
    if len(arr) == 0:
        return (0.0, 0.0)
    stats = [metric(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(n)]
    return tuple(np.percentile(stats, [2.5, 97.5]))


def _boot_metric(y_true, y_pred, metric, n: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    stats = [metric(np.asarray(y_true)[s], np.asarray(y_pred)[s]) for s in
             (idx[rng.integers(0, len(idx), len(idx))] for _ in range(n))]
    return tuple(np.percentile(stats, [2.5, 97.5]))


def _paired_boot(y_true, pred_a, pred_b, metric, n: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    y = np.asarray(y_true)
    a, b = np.asarray(pred_a), np.asarray(pred_b)
    diffs = []
    for _ in range(n):
        s = idx[rng.integers(0, len(idx), len(idx))]
        diffs.append(metric(y[s], b[s]) - metric(y[s], a[s]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def _per_class(y_true, y_pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=TYPES, zero_division=0
    )
    return {
        c: {"precision": round(float(p), 3), "recall": round(float(r), 3), "f1": round(float(s), 3)}
        for c, p, r, s in zip(TYPES, precision, recall, f1)
    }


def _f1_macro(y_true, y_pred) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def evaluate(
    decisions_by_engine: dict[str, list[Decision]],
    feedbacks: list[Feedback],
    labels: dict[str, dict],
    output_dir: str | Path | None = None,
) -> dict:
    by_id = {f.feedback_id: f for f in feedbacks}
    ids = [f.feedback_id for f in feedbacks if f.feedback_id in labels]
    y_true = [labels[i]["feedback_type"] for i in ids]
    y_action = [labels[i]["expected_action"] for i in ids]
    existing = [i for i in ids if labels[i]["primary_issue_id"] != "NEW"]
    new_issue_ids = [i for i in ids if labels[i]["primary_issue_id"] == "NEW"]

    results = {}
    for name, decisions in decisions_by_engine.items():
        dmap = {d.feedback_id: d for d in decisions}
        ds = [dmap[i] for i in ids if i in dmap]
        y_pred = [d.feedback_type for d in ds]
        actions = [d.action for d in ds]
        cands = [d.candidate_ids for d in ds]

        f1 = _f1_macro(y_true, y_pred)
        f1_ci = _boot_metric(y_true, y_pred, _f1_macro)
        act_acc = accuracy_score(y_action, actions)
        act_ci = _boot_metric(y_action, actions, accuracy_score)

        hit1 = hit3 = mrr = 0
        for i in ids:
            gold = labels[i]["primary_issue_id"]
            if gold == "NEW":
                continue
            c = dmap[i].candidate_ids if i in dmap else []
            if c and c[0] == gold:
                hit1 += 1
            if gold in c[:3]:
                hit3 += 1
            if gold in c:
                mrr += 1 / (c.index(gold) + 1)
        denom = max(1, len(existing))
        hits3_flags = np.array([1.0 if gold in (dmap[i].candidate_ids[:3] if i in dmap else []) else 0.0
                                for i, gold in [(i, labels[i]["primary_issue_id"]) for i in existing]])
        hit3_ci = _boot(hits3_flags, np.mean)

        exact_bugs = sum(
            1 for i in existing
            if i in dmap and dmap[i].matched_issue_id == labels[i]["primary_issue_id"]
        )
        new_hits = sum(
            1 for i in new_issue_ids
            if i in dmap and dmap[i].matched_issue_id in (None, "NEW")
        )

        auto_ds = [d for d in ds if d.auto]
        auto_correct = sum(1 for d in auto_ds if d.action == labels[d.feedback_id]["expected_action"])
        latency = sorted(d.latency_ms for d in ds)
        total_tok = sum(d.prompt_tokens + d.completion_tokens for d in ds)

        results[name] = {
            "n": len(ds),
            "classification_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(f1, 4),
            "macro_f1_ci": [round(x, 4) for x in f1_ci],
            "per_class": _per_class(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=TYPES).tolist(),
            "hit_at_1": round(hit1 / denom, 4),
            "hit_at_3": round(hit3 / denom, 4),
            "hit_at_3_ci": [round(x, 4) for x in hit3_ci],
            "mrr": round(mrr / denom, 4),
            "exact_issue_link_accuracy": round(exact_bugs / denom, 4),
            "new_issue_recall": round(new_hits / max(1, len(new_issue_ids)), 4),
            "expected_action_accuracy": round(float(act_acc), 4),
            "expected_action_ci": [round(x, 4) for x in act_ci],
            "auto_coverage": round(len(auto_ds) / max(1, len(ds)), 4),
            "auto_precision": round(auto_correct / max(1, len(auto_ds)), 4),
            "human_review_rate": round(1 - len(auto_ds) / max(1, len(ds)), 4),
            "human_reasons": dict(Counter(d.human_reason for d in ds if d.human_reason)),
            "tokens_total": total_tok,
            "tokens_per_100": round(total_tok * 100 / max(1, len(ds))),
            "p50_latency_ms": int(latency[len(latency) // 2]) if latency else 0,
            "p95_latency_ms": int(latency[int(len(latency) * 0.95)]) if latency else 0,
        }

    paired = {}
    names = list(decisions_by_engine)
    if len(names) >= 2:
        base = names[0]
        y_map = {i: labels[i]["feedback_type"] for i in ids}
        a_map = {d.feedback_id: d.feedback_type for d in decisions_by_engine[base]}
        gold_existing = [i for i in existing if i in y_map]
        for other in names[1:]:
            b_map = {d.feedback_id: d.feedback_type for d in decisions_by_engine[other]}
            f1_diff = _paired_boot([y_map[i] for i in ids], [a_map.get(i, "other") for i in ids],
                                   [b_map.get(i, "other") for i in ids], _f1_macro)
            a_c = {d.feedback_id: d.candidate_ids for d in decisions_by_engine[base]}
            b_c = {d.feedback_id: d.candidate_ids for d in decisions_by_engine[other]}
            a_hit = [1.0 if labels[i]["primary_issue_id"] in a_c.get(i, [])[:3] else 0.0 for i in gold_existing]
            b_hit = [1.0 if labels[i]["primary_issue_id"] in b_c.get(i, [])[:3] else 0.0 for i in gold_existing]
            diffs = []
            rng = np.random.default_rng(42)
            arr = np.arange(len(gold_existing))
            for _ in range(1000):
                s = arr[rng.integers(0, len(arr), len(arr))]
                diffs.append(float(np.mean(np.asarray(b_hit)[s] - np.asarray(a_hit)[s])))
            paired[f"{other}_minus_{base}"] = {
                "macro_f1_diff": [round(x, 4) for x in f1_diff],
                "hit3_diff": [round(float(np.mean(diffs)), 4), round(float(np.percentile(diffs, 2.5)), 4),
                              round(float(np.percentile(diffs, 97.5)), 4)],
            }

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_labeled": len(ids),
        "n_existing_issue": len(existing),
        "n_new_issue": len(new_issue_ids),
        "label_distribution": dict(Counter(y_true)),
        "results": results,
        "paired_bootstrap": paired,
    }
    out_dir = Path(output_dir or ROOT / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "eval.md").write_text(render_report(out), encoding="utf-8")
    return out


def render_report(out: dict) -> str:
    lines = [
        "# 统一评估集对比报告",
        "",
        f"生成时间：{out['generated_at']} · 标注样本：{out['n_labeled']} 条 "
        f"（已有问题 {out['n_existing_issue']}、新问题 {out['n_new_issue']}）",
        f"类型分布：{out['label_distribution']}",
        "",
        "## 结果总览",
        "",
        "| 方法 | Macro-F1 [95%CI] | Hit@1 | Hit@3 [95%CI] | MRR | 新问题召回 | 处置准确率 | 自动覆盖率 | 自动处置精确率 | 人工复核率 | tokens/100条 | p95(ms) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in out["results"].items():
        lines.append(
            f"| {name} | {r['macro_f1']:.3f} [{r['macro_f1_ci'][0]:.3f},{r['macro_f1_ci'][1]:.3f}] "
            f"| {r['hit_at_1']:.3f} | {r['hit_at_3']:.3f} [{r['hit_at_3_ci'][0]:.3f},{r['hit_at_3_ci'][1]:.3f}] "
            f"| {r['mrr']:.3f} | {r['new_issue_recall']:.3f} | {r['expected_action_accuracy']:.3f} "
            f"| {r['auto_coverage']:.3f} | {r['auto_precision']:.3f} | {r['human_review_rate']:.3f} "
            f"| {r['tokens_per_100']} | {r['p95_latency_ms']} |"
        )
    lines += ["", "## 配对 Bootstrap（相对 B0 的差值，95%CI）", ""]
    for k, v in out["paired_bootstrap"].items():
        lines.append(f"- `{k}`：Macro-F1 {v['macro_f1_diff'][0]:+.3f} [{v['macro_f1_diff'][1]:+.3f},{v['macro_f1_diff'][2]:+.3f}]；"
                     f"Hit@3 {v['hit3_diff'][0]:+.3f} [{v['hit3_diff'][1]:+.3f},{v['hit3_diff'][2]:+.3f}]")
    lines += ["", "## 分类明细（各类 P/R/F1）", ""]
    for name, r in out["results"].items():
        lines.append(f"### {name}")
        lines.append("| 类型 | Precision | Recall | F1 |")
        lines.append("|---|---|---|---|")
        for c, m in r["per_class"].items():
            lines.append(f"| {c} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")
        lines.append(f"人工复核原因：{r['human_reasons']}")
        lines.append("")
    lines += [
        "## 解读与局限",
        "",
        "- 自动覆盖率指无需人工即可进入最终处置的比例；新问题按策略仅出草稿、必须人工确认，因此计入人工复核。",
        "- 词面基线（B0/B1）的 `match_conf` 是未经概率校准的启发式值，主要比较检索排序与规则分流，不代表真实概率。",
        "- 评估集是单一时间段、单一应用、英文短评；结论不可外推到多语言或完整工单系统。",
        "- 问题库由历史数据自动聚类生成，生产环境须人工策展与合并。",
    ]
    return "\n".join(lines) + "\n"
