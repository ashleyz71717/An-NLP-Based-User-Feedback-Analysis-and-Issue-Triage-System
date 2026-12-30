"""Raw dataset loading, time split and deduplication."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .config import load_config
from .models import Feedback

REQUIRED_COLUMNS = {"package_name", "review_id", "content", "score", "at_utc", "review_created_version"}


def load_raw(path: str | Path, app_package: str | None = None) -> tuple[list[Feedback], dict]:
    cfg = load_config()
    app_package = app_package or cfg["app_package"]
    rows: list[Feedback] = []
    seen_ids: set[str] = set()
    stats: Counter = Counter()
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"原始 CSV 缺少列: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            if (row.get("package_name") or "").strip() != app_package:
                continue
            stats["app_rows"] += 1
            text = (row.get("content") or "").strip()
            if not text:
                stats["empty"] += 1
                continue
            rid = (row.get("review_id") or "").strip()
            if not rid:
                stats["missing_id"] += 1
                continue
            if rid in seen_ids:
                stats["duplicate_id"] += 1
                continue
            try:
                rating = int((row.get("score") or "0").strip())
            except ValueError:
                stats["invalid_rating"] += 1
                continue
            seen_ids.add(rid)
            rows.append(Feedback(
                feedback_id=rid,
                date=(row.get("at_utc") or "")[:10],
                text=text,
                rating=rating,
                version=(row.get("review_created_version") or "").strip(),
            ))
    stats["valid"] = len(rows)
    return rows, dict(stats)


def split_by_date(rows: list[Feedback], cutoff: str) -> tuple[list[Feedback], list[Feedback]]:
    """History is strictly before cutoff; evaluation is on/after cutoff."""
    history = [r for r in rows if r.date < cutoff]
    future = [r for r in rows if r.date >= cutoff]
    return history, future


def dedupe(rows: list[Feedback], seen_keys: set[str] | None = None) -> tuple[list[Feedback], set[str]]:
    seen = set(seen_keys or ())
    out: list[Feedback] = []
    for r in rows:
        key = r.content_key
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out, seen


def stratified_sample(
    rows: list[Feedback],
    quota: dict[str, int],
    seed: int = 42,
) -> list[Feedback]:
    """Deterministic stratified sampling by rating bucket."""
    import random
    rng = random.Random(seed)
    buckets: dict[str, list[Feedback]] = {"negative": [], "neutral": [], "positive": []}
    for r in rows:
        if r.rating <= 2:
            buckets["negative"].append(r)
        elif r.rating == 3:
            buckets["neutral"].append(r)
        else:
            buckets["positive"].append(r)
    chosen: list[Feedback] = []
    for name, limit in quota.items():
        pool = sorted(buckets[name], key=lambda x: x.feedback_id)
        rng.shuffle(pool)
        chosen.extend(pool[:limit])
    return sorted(chosen, key=lambda x: (x.date, x.feedback_id))
