"""Core data structures."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Feedback:
    feedback_id: str
    date: str
    text: str
    rating: int
    version: str = ""
    source: str = "Google Play"
    app: str = "ChatGPT"

    @property
    def content_key(self) -> str:
        from .preprocess import content_key
        return content_key(self.text)


@dataclass
class Issue:
    issue_id: str
    title: str
    description: str
    component: str
    owner: str
    aliases: list[str] = field(default_factory=list)
    example_quotes: list[str] = field(default_factory=list)
    first_seen: str = ""
    last_seen: str = ""
    size: int = 0
    status: str = "open"

    def searchable_text(self) -> str:
        return " ".join([self.title, self.description, *self.aliases, *self.example_quotes])


@dataclass
class Decision:
    feedback_id: str
    engine: str
    feedback_type: str
    type_conf: float
    component: str
    owner: str
    priority: str
    matched_issue_id: str | None
    match_conf: float
    margin: float
    evidence_quote: str
    rationale: str
    action: str
    auto: bool
    human_reason: str = ""
    candidate_ids: list[str] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_trace: list[str] = field(default_factory=list)

    def to_row(self) -> dict:
        return {
            "feedback_id": self.feedback_id,
            "engine": self.engine,
            "feedback_type": self.feedback_type,
            "type_conf": round(self.type_conf, 3),
            "component": self.component,
            "owner": self.owner,
            "priority": self.priority,
            "matched_issue_id": self.matched_issue_id or "NEW",
            "match_conf": round(self.match_conf, 3),
            "margin": round(self.margin, 3),
            "evidence_quote": self.evidence_quote,
            "rationale": self.rationale,
            "action": self.action,
            "auto": self.auto,
            "human_reason": self.human_reason,
            "candidate_ids": ";".join(self.candidate_ids),
            "risk_flags": ";".join(self.risk_flags),
            "latency_ms": self.latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tool_trace": " -> ".join(self.tool_trace),
        }
