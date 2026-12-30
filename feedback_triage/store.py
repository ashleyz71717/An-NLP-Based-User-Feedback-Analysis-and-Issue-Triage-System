"""SQLite persistence for decisions, human overrides and audit log."""

from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

from .config import ROOT
from .models import Decision


class Store:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or ROOT / "data" / "triage.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS decisions (
                feedback_id TEXT NOT NULL,
                engine TEXT NOT NULL,
                feedback_type TEXT, type_conf REAL, component TEXT, owner TEXT, priority TEXT,
                matched_issue_id TEXT, match_conf REAL, margin REAL, evidence_quote TEXT,
                rationale TEXT, action TEXT, auto INTEGER, human_reason TEXT,
                candidate_ids TEXT, risk_flags TEXT, latency_ms INTEGER,
                prompt_tokens INTEGER, completion_tokens INTEGER, tool_trace TEXT,
                created_at TEXT, PRIMARY KEY (feedback_id, engine)
            );
            CREATE TABLE IF NOT EXISTS reviews (
                feedback_id TEXT PRIMARY KEY,
                action TEXT NOT NULL,
                matched_issue_id TEXT,
                note TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feedback_id TEXT NOT NULL,
                event TEXT NOT NULL,
                detail TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """)

    def save_decisions(self, decisions: list[Decision]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                """INSERT OR REPLACE INTO decisions VALUES (
                    :feedback_id,:engine,:feedback_type,:type_conf,:component,:owner,:priority,
                    :matched_issue_id,:match_conf,:margin,:evidence_quote,:rationale,:action,
                    :auto,:human_reason,:candidate_ids,:risk_flags,:latency_ms,
                    :prompt_tokens,:completion_tokens,:tool_trace,:created_at)""",
                [{**d.to_row(), "auto": int(d.auto), "created_at": now,
                  "candidate_ids": json.dumps(d.candidate_ids),
                  "risk_flags": json.dumps(d.risk_flags),
                  "tool_trace": json.dumps(d.tool_trace)} for d in decisions],
            )

    def get_decisions(self, engine: str | None = None) -> list[dict]:
        with closing(self._connect()) as conn:
            if engine:
                rows = conn.execute("SELECT * FROM decisions WHERE engine=?", (engine,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM decisions").fetchall()
        return [dict(r) for r in rows]

    def override(self, feedback_id: str, action: str, matched_issue_id: str | None, note: str = "") -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?)",
                (feedback_id, action, matched_issue_id, note.strip(), now),
            )
            conn.execute(
                "INSERT INTO audit_log (feedback_id,event,detail,created_at) VALUES (?,?,?,?)",
                (feedback_id, "human_override", json.dumps({"action": action, "issue": matched_issue_id, "note": note}, ensure_ascii=False), now),
            )

    def get_reviews(self) -> dict[str, dict]:
        with closing(self._connect()) as conn:
            return {r["feedback_id"]: dict(r) for r in conn.execute("SELECT * FROM reviews")}

    def export_csv(self, rows: list[dict]) -> bytes:
        buf = StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue().encode("utf-8-sig")
