"""Three comparable engines: B0 TF-IDF baseline, B1 BM25/RRF, B2 LLM agent."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .config import load_config
from .llm_client import LLMClient, extract_json
from .models import Decision, Feedback, Issue
from .policy import apply_gate, classify_component, priority_for, risk_flags
from .preprocess import normalize_text, tokenize
from .retrieval import Retriever

TAXONOMY_TEXT = """bug: reports a concrete malfunction, crash, error, failure, broken feature, or data/access problem
feature_request: asks for a new feature, capability, integration, or improvement that does not yet exist
question: asks how to use the app or seeks information/help without reporting a defect
praise: positive appreciation with no actionable defect or request
other: spam, off-topic, pure emoji, or a vague complaint with no actionable detail"""

BUG_CUES = ("crash", "error", "not working", "doesn't work", "doesnt work", "won't work", "wont work",
            "cant ", "cannot ", "fail", "broken", "stuck", "freeze", "slow", "bug", "glitch",
            "loading", "issue with", "problem with", "stopped", "unable to", "does not work")
FEATURE_CUES = ("please add", "add ", "wish", "would be nice", "please allow", "allow ", "support ",
                "feature request", "could you", "make it possible", "option to", "ability to")
PRAISE_CUES = ("love", "great", "amazing", "excellent", "awesome", "best ", "good app", "thank you",
               "thanks", "fantastic", "wonderful", "helpful", "superb")
QUESTION_STARTS = ("how ", "what ", "why ", "where ", "when ", "can i ", "is it ", "does ", "do i ", "who ")


def rule_classify(text: str) -> tuple[str, float]:
    low = normalize_text(text)
    has_bug = any(c in low for c in BUG_CUES)
    has_feature = any(c in low for c in FEATURE_CUES)
    if any(c in low for c in PRAISE_CUES) and not has_bug and not has_feature:
        return "praise", 0.90
    if has_bug:
        return "bug", 0.85
    if has_feature:
        return "feature_request", 0.85
    if "?" in text or low.startswith(QUESTION_STARTS):
        return "question", 0.80
    if len(text.strip()) < 25 or len(tokenize(text)) < 4:
        return "other", 0.85
    return "other", 0.70


class BaseEngine:
    name = "base"
    def __init__(self, issues: list[Issue]):
        self.issues = [i for i in issues if i.status == "open"]
        self.retriever = Retriever(self.issues)
        self.cfg = load_config()

    def _finalize(
        self,
        fb: Feedback,
        ftype: str,
        tconf: float,
        matched: str | None,
        mconf: float,
        margin: float,
        candidates: list[str],
        evidence: str,
        rationale: str,
        tool_trace: list[str],
        started: float,
        p_tokens: int = 0,
        c_tokens: int = 0,
        problems: list[str] | None = None,
    ) -> Decision:
        comp, owner = classify_component(fb.text, self.cfg)
        risks = risk_flags(fb.text, self.cfg)
        action, auto, reason = apply_gate(ftype, tconf, matched, mconf, margin, fb.text, risks, comp, self.cfg)
        if problems:
            action, auto = "human_review", False
            reason = ";".join(problems + ([reason] if reason else []))
        priority = priority_for(ftype, fb.rating, risks, self.cfg)
        return Decision(
            feedback_id=fb.feedback_id,
            engine=self.name,
            feedback_type=ftype,
            type_conf=tconf,
            component=comp,
            owner=owner,
            priority=priority,
            matched_issue_id=matched,
            match_conf=mconf,
            margin=margin,
            evidence_quote=evidence[:180],
            rationale=rationale[:300],
            action=action,
            auto=auto,
            human_reason=reason,
            candidate_ids=candidates,
            risk_flags=risks,
            latency_ms=int((time.perf_counter() - started) * 1000),
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            tool_trace=tool_trace,
        )


class BaselineEngine(BaseEngine):
    """B0: v0-style TF-IDF cosine retrieval + keyword rule classification."""
    name = "B0_tfidf_rule"

    def decide(self, fb: Feedback) -> Decision:
        t0 = time.perf_counter()
        ftype, tconf = rule_classify(fb.text)
        scores = self.retriever.tfidf_scores(fb.text)
        order = np.argsort(-scores)
        top = [(self.issues[int(i)].issue_id, float(scores[int(i)])) for i in order if scores[int(i)] > 0][:3]
        matched = top[0][0] if top else None
        mconf = top[0][1] if top else 0.0
        margin = (top[0][1] - top[1][1]) if len(top) >= 2 else mconf
        evidence = next((q for q in self.issues[int(order[0])].example_quotes if q), "") if top else ""
        return self._finalize(
            fb, ftype, tconf, matched, mconf, margin, [i for i, _ in top],
            evidence, "TF-IDF cosine top-3 over canonical issues", ["tfidf_cosine"],
            t0,
        )


class RetrievalEngine(BaseEngine):
    """B1: BM25 + TF-IDF reciprocal rank fusion + keyword rule classification."""
    name = "B1_bm25_rrf_rule"

    def decide(self, fb: Feedback) -> Decision:
        t0 = time.perf_counter()
        ftype, tconf = rule_classify(fb.text)
        hits = self.retriever.query(fb.text, top_k=5)
        candidates = [h["issue_id"] for h in hits]
        top = hits[0] if hits else None
        matched = top["issue_id"] if top else None
        mconf = min(1.0, top["bm25"] / (top["bm25"] + 5.0)) if top else 0.0
        margin = (mconf - min(1.0, hits[1]["bm25"] / (hits[1]["bm25"] + 5.0))) if len(hits) >= 2 else mconf
        issue_by_id = {i.issue_id: i for i in self.issues}
        evidence = next((q for q in issue_by_id[matched].example_quotes if q), "") if matched and matched in issue_by_id else ""
        return self._finalize(
            fb, ftype, tconf, matched, mconf, margin, candidates,
            evidence, "BM25 + TF-IDF RRF top-5, deterministic gate", ["bm25", "tfidf", "rrf"],
            t0,
        )


class LLMAgentEngine(BaseEngine):
    """B2: LLM classification + explicit retrieval tool + LLM match judge + code policy gate."""
    name = "B2_llm_agent"

    def __init__(self, issues: list[Issue], llm: LLMClient | None = None):
        super().__init__(issues)
        self.llm = llm or LLMClient()
        self.by_id = {i.issue_id: i for i in issues}

    def search_issues(self, text: str, top_k: int = 5) -> list[dict]:
        hits = self.retriever.query(text, top_k=top_k)
        for h in hits:
            issue = self.by_id[h["issue_id"]]
            h["title"] = issue.title
            h["description"] = issue.description
            h["quotes"] = issue.example_quotes[:2]
        return hits

    def decide(self, fb: Feedback) -> Decision:
        t0 = time.perf_counter()
        trace: list[str] = []
        p_tok = c_tok = 0
        problems: list[str] = []
        classify_msgs = [{
            "role": "user",
            "content": (
                "You are an issue triage classifier for English user reviews of the ChatGPT Android app.\n"
                f"Types:\n{TAXONOMY_TEXT}\n"
                "Return strict JSON only: {\"type\": one of bug|feature_request|question|praise|other, "
                "\"confidence\": float 0-1, \"evidence_quote\": short verbatim quote <=120 chars, "
                "\"rationale\": <=25 words}.\n"
                f"Review (rating {fb.rating}/5): {fb.text!r}"
            ),
        }]
        try:
            raw, usage = self.llm.chat(classify_msgs)
            obj = extract_json(raw)
            ftype = obj["type"] if obj.get("type") in {"bug", "feature_request", "question", "praise", "other"} else "other"
            tconf = float(obj.get("confidence", 0.0))
            evidence = str(obj.get("evidence_quote") or "")
            rationale = str(obj.get("rationale") or "")
            p_tok += usage.get("prompt_tokens", 0)
            c_tok += usage.get("completion_tokens", 0)
            trace.append("llm.classify")
        except Exception as exc:
            ftype, tconf = rule_classify(fb.text)
            evidence, rationale = "", f"LLM classify failed: {type(exc).__name__}"
            problems.append("llm_classify_error")
            trace.append("llm.classify(failed)")

        matched: str | None = None
        mconf = margin = 0.0
        candidates: list[str] = []
        if ftype in {"bug", "feature_request"}:
            try:
                hits = self.search_issues(fb.text, top_k=5)
                candidates = [h["issue_id"] for h in hits]
                trace.append("tool.search_issues(top5)")
                cand_text = "\n".join(
                    f"- {h['issue_id']} | {h['title']} | {h['description']} | examples: {' // '.join(h['quotes'])}"
                    for h in hits
                )
                match_msgs = [{
                    "role": "user",
                    "content": (
                        "Decide whether this user review reports one of the candidate catalog issues, or a NEW issue.\n"
                        'Return strict JSON only: {"matched_issue_id": "ISS-xxx" or "NEW", '
                        '"confidence": float 0-1, "second_best_confidence": float 0-1, '
                        '"evidence_quote": short verbatim quote <=120 chars, "rationale": <=25 words}.\n'
                        "Use NEW when none of the candidates describes the same underlying problem/request. "
                        "Do not invent issue IDs.\n"
                        f"Review (rating {fb.rating}/5): {fb.text!r}\n"
                        f"Candidates:\n{cand_text}"
                    ),
                }]
                raw2, usage2 = self.llm.chat(match_msgs)
                obj2 = extract_json(raw2)
                pred = str(obj2.get("matched_issue_id") or "NEW").strip()
                matched = pred if pred in self.by_id else None
                mconf = float(obj2.get("confidence", 0.0))
                second = float(obj2.get("second_best_confidence", 0.0))
                margin = max(0.0, mconf - second)
                if obj2.get("evidence_quote"):
                    evidence = str(obj2["evidence_quote"])
                rationale = (rationale + " | " + str(obj2.get("rationale") or "")).strip(" |")
                p_tok += usage2.get("prompt_tokens", 0)
                c_tok += usage2.get("completion_tokens", 0)
                trace.append("llm.match_judge")
            except Exception as exc:
                problems.append("llm_match_error")
                trace.append("llm.match_judge(failed)")

        return self._finalize(
            fb, ftype, tconf, matched, mconf, margin, candidates,
            evidence, rationale, trace, t0, p_tok, c_tok, problems,
        )
