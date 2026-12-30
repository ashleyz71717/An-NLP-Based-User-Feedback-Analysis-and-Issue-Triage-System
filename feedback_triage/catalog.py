"""Build a frozen canonical issue catalog from pre-cutoff historical feedback."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import ROOT, load_config
from .ingest import dedupe
from .llm_client import LLMClient, extract_json
from .models import Feedback, Issue
from .policy import classify_component
from .preprocess import tokenize

FEATURE_CUES = ("add ", "please ", "wish ", "allow ", "support ", "can you", "would be nice", "feature", "option to", "ability to")


def _select_candidates(history: list[Feedback], limit: int = 3000) -> list[Feedback]:
    picks = [
        r for r in history
        if len(r.content_key) >= 22
        and (r.rating <= 3 or any(cue in r.text.lower() for cue in FEATURE_CUES))
    ]
    picks, _ = dedupe(sorted(picks, key=lambda x: x.feedback_id))
    if len(picks) > limit:
        step = len(picks) / limit
        picks = [picks[int(i * step)] for i in range(limit)]
    return picks


def build_catalog(
    history: list[Feedback],
    k: int | None = None,
    llm: LLMClient | None = None,
    output: str | Path | None = None,
) -> list[Issue]:
    cfg = load_config()
    k = k or cfg["catalog_clusters"]
    picks = _select_candidates(history)
    texts = [r.text for r in picks]
    vec = TfidfVectorizer(
        tokenizer=lambda s: tokenize(s),
        token_pattern=None,
        lowercase=False,
        sublinear_tf=True,
        min_df=2,
        ngram_range=(1, 2),
    )
    matrix = vec.fit_transform(texts)
    k = min(k, matrix.shape[0] - 1)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(matrix)
    terms = np.array(vec.get_feature_names_out())
    centroid = km.cluster_centers_

    raw_clusters = []
    for cid in range(k):
        idx = np.where(labels == cid)[0]
        if len(idx) == 0:
            continue
        top_terms = [str(t) for t in terms[np.argsort(-centroid[cid])[:8]]]
        sims = cosine_similarity(matrix[idx], centroid[cid].reshape(1, -1))[0]
        order = idx[np.argsort(-sims)]
        quotes = []
        for i in order:
            t = texts[int(i)].strip()
            if 28 <= len(t) <= 220 and t not in quotes:
                quotes.append(t)
            if len(quotes) == 3:
                break
        comp_counts = Counter(classify_component(texts[int(i)], cfg)[0] for i in idx)
        component = comp_counts.most_common(1)[0][0]
        comp_cfg = next(c for c in cfg["components"] if c["id"] == component)
        dates = [picks[int(i)].date for i in idx]
        raw_clusters.append({
            "size": int(len(idx)),
            "component": component,
            "component_name": comp_cfg["name"],
            "owner": comp_cfg["owner"],
            "top_terms": top_terms,
            "example_quotes": quotes,
            "first_seen": min(dates),
            "last_seen": max(dates),
        })
    raw_clusters.sort(key=lambda c: (-c["size"], c["component"]))

    issues: list[Issue] = []
    for n, c in enumerate(raw_clusters, start=1):
        issue_id = f"ISS-{n:03d}"
        title, description, aliases = _name_cluster(c, llm)
        issues.append(Issue(
            issue_id=issue_id,
            title=title,
            description=description,
            component=c["component"],
            owner=c["owner"],
            aliases=aliases or c["top_terms"][:5],
            example_quotes=c["example_quotes"],
            first_seen=c["first_seen"],
            last_seen=c["last_seen"],
            size=c["size"],
        ))

    out_path = Path(output or ROOT / "data" / "issue_catalog.json")
    payload = {
        "metadata": {
            "source": "Mendeley Data DOI 10.17632/dnkdxxdpzk.1 (CC BY 4.0)",
            "app_package": cfg["app_package"],
            "history_cutoff_exclusive": cfg["history_cutoff"],
            "method": "TF-IDF + KMeans on pre-cutoff negative/feature feedback; LLM-generated canonical titles; keyword-based component/owner mapping",
            "candidate_count": len(picks),
            "cluster_count": len(issues),
            "caveat": "Auto-generated catalog for prototype/evaluation; production catalog must be human-curated.",
        },
        "issues": [i.__dict__ for i in issues],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return issues


def _name_cluster(c: dict, llm: LLMClient | None) -> tuple[str, str, list[str]]:
    fallback_title = f"{c['component_name']}: {' / '.join(c['top_terms'][:4])}"
    fallback_desc = f"Recurring {c['component_name'].lower()} issue reported in {c['size']} historical reviews."
    if llm is None:
        return fallback_title, fallback_desc, c["top_terms"][:5]
    prompt = (
        "You are a product triage specialist. Given sample user reviews of the ChatGPT Android app "
        "that form one cluster, write a canonical issue entry based ONLY on these reviews.\n"
        'Return strict JSON: {"title": str (<=10 words, specific, e.g. "Cannot upload PDF files to chat"), '
        '"description": str (one sentence describing the recurring problem or request), '
        '"aliases": list[str] (3-6 short phrases/keywords users use)}.\n'
        f"Component: {c['component_name']}\n"
        f"Top terms: {', '.join(c['top_terms'])}\n"
        "Reviews:\n" + "\n".join(f"- {q}" for q in c["example_quotes"])
    )
    try:
        raw, _ = llm.chat([{"role": "user", "content": prompt}])
        obj = extract_json(raw)
        title = str(obj.get("title") or fallback_title).strip()[:120]
        desc = str(obj.get("description") or fallback_desc).strip()[:300]
        aliases = [str(a).strip() for a in obj.get("aliases", []) if str(a).strip()][:8]
        return title, desc, aliases
    except Exception:
        return fallback_title, fallback_desc, c["top_terms"][:5]


def load_catalog(path: str | Path | None = None) -> list[Issue]:
    p = Path(path or ROOT / "data" / "issue_catalog.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    return [Issue(**item) for item in data["issues"]]
