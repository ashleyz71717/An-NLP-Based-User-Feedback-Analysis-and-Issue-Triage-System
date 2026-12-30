"""Deterministic routing, priority and human-review policy."""

from __future__ import annotations

from .config import load_config
from .preprocess import normalize_text


def classify_component(text: str, cfg: dict | None = None) -> tuple[str, str]:
    cfg = cfg or load_config()
    low = normalize_text(text)
    best_id, best_name, best_score = "general", "General / Needs Classification", 0
    for comp in cfg["components"]:
        hit = sum(1 for kw in comp["keywords"] if kw.lower() in low)
        if hit > best_score:
            best_id, best_name, best_score = comp["id"], comp["name"], hit
    owner = next((c["owner"] for c in cfg["components"] if c["id"] == best_id), "Triage Ops")
    return best_id, owner


def risk_flags(text: str, cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    low = normalize_text(text)
    return [kw for kw in cfg["risk_keywords"] if kw.lower() in low]


def priority_for(
    feedback_type: str,
    rating: int,
    risks: list[str],
    cfg: dict | None = None,
    burst_count: int = 0,
) -> str:
    cfg = cfg or load_config()
    rules = cfg["priority_rules"]
    low = ""
    if risks or (feedback_type in {"bug", "feature_request"} and rating <= 2):
        if risks:
            return "P0"
    if feedback_type not in {"bug", "feature_request", "question"}:
        return "P3"
    if burst_count >= rules["burst_threshold"]:
        return "P1"
    return "P2" if feedback_type in {"bug", "feature_request"} else "P3"


def apply_gate(
    feedback_type: str,
    type_conf: float,
    matched_issue_id: str | None,
    match_conf: float,
    margin: float,
    text: str,
    risks: list[str],
    component: str,
    cfg: dict | None = None,
) -> tuple[str, bool, str]:
    """Return (action, auto, human_reason). All policy logic is explicit code."""
    cfg = cfg or load_config()
    t = cfg["thresholds"]
    if len(text.strip()) < 12:
        return "human_review", False, "too_short"
    if risks:
        return "human_review", False, "risk_flag"
    if feedback_type in {"praise", "other", "question"}:
        if type_conf >= t["ignore_conf_auto"]:
            return "no_action", True, ""
        return "human_review", False, "low_type_conf"
    if len(text.strip()) < t["min_text_chars"]:
        return "human_review", False, "too_little_detail"
    if matched_issue_id:
        if (
            match_conf >= t["match_conf_auto"]
            and margin >= t["match_margin_auto"]
            and type_conf >= t["type_conf_auto"]
        ):
            return "link_existing", True, ""
        return "human_review", False, "low_conf_or_close_call"
    if type_conf >= t["new_issue_conf_auto"] and component != "general":
        return "new_issue_draft", False, "new_issue_requires_confirmation"
    return "human_review", False, "low_type_conf"
