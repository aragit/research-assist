"""Structured decision logging for the Medario QA router (Phase 3 task 4).

Persists one row per routing decision to a ``decision_logs`` SQLite table with
these fields (per the spec):

    query_id, session_id, normalized_query, slots, path_scores, route,
    confidence, degraded, latency_ms_json, kb_version

PII redaction is applied to every text field (``normalized_query`` and any
free-form slot values) BEFORE the write, via :mod:`src.rag.pii.redact_pii`
(allowlist-aware).  The schema is created idempotently.

Usage::

    from src.rag.decision_log import DecisionLogger
    dl = DecisionLogger(db_path)
    dl.log(query_id=..., session_id=..., normalized_query=..., slots=...,
           path_scores={...}, route="kb", confidence=0.93, degraded=False,
           latency_ms_json="{\"total\": 42}", kb_version="...")

Deterministic and read-only apart from the insert; never raises into the caller
(logging failures are swallowed and surfaced via ``last_error``).
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from src.rag.pii import redact_pii

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #

_DECISION_LOG_COLUMNS = {
    "query_id": "TEXT",
    "session_id": "TEXT",
    "normalized_query": "TEXT",
    "slots": "TEXT",            # JSON dict
    "path_scores": "TEXT",      # JSON dict (retrieval path scores)
    "route": "TEXT",
    "confidence": "REAL",
    "degraded": "INTEGER NOT NULL DEFAULT 0",
    "latency_ms_json": "TEXT",  # JSON object of latency breakdown
    "kb_version": "TEXT",
    "created_at": "TEXT",
}


def _table_columns(conn: sqlite3.Connection, table: str) -> list:
    cur = conn.execute(f"PRAGMA table_info({table})")
    return [r[1] for r in cur.fetchall()]


def ensure_decision_log_schema(conn: sqlite3.Connection) -> None:
    """Create decision_logs if missing and ADD any missing columns (idempotent)."""
    conn.execute(
        """CREATE TABLE IF NOT EXISTS decision_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query_id TEXT,
            session_id TEXT,
            normalized_query TEXT,
            slots TEXT,
            path_scores TEXT,
            route TEXT,
            confidence REAL,
            degraded INTEGER NOT NULL DEFAULT 0,
            latency_ms_json TEXT,
            kb_version TEXT,
            created_at TEXT
        )"""
    )
    existing = set(_table_columns(conn, "decision_logs"))
    for col, decl in _DECISION_LOG_COLUMNS.items():
        if col not in existing:
            # created_at has no default here; backfill handled on insert.
            conn.execute(f"ALTER TABLE decision_logs ADD COLUMN {col} {decl}")
    # Backfill created_at ISO for rows still NULL.
    conn.execute(
        "UPDATE decision_logs SET created_at = datetime('now') "
        "WHERE created_at IS NULL OR created_at = ''"
    )
    conn.commit()


# --------------------------------------------------------------------------- #
# Redaction helpers
# --------------------------------------------------------------------------- #

def _redact_obj(obj: Any) -> Any:
    """Recursively redact strings inside dicts/lists (slots, path_scores)."""
    if isinstance(obj, str):
        return redact_pii(obj)
    if isinstance(obj, dict):
        return {k: _redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_redact_obj(v) for v in obj]
    return obj


def _dump_json(obj: Any) -> Optional[str]:
    if obj is None:
        return None
    return json.dumps(_redact_obj(obj), ensure_ascii=False, default=str)


def _new_query_id() -> str:
    return uuid.uuid4().hex


# --------------------------------------------------------------------------- #
# Logger
# --------------------------------------------------------------------------- #

class DecisionLogger:
    """Persist structured, PII-redacted routing decisions."""

    def __init__(self, db_path: str, *, enabled: bool = True):
        self.db_path = db_path
        self.enabled = enabled
        self.last_error: Optional[str] = None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        ensure_decision_log_schema(conn)
        return conn

    def log(
        self,
        *,
        query_id: Optional[str] = None,
        session_id: Optional[str] = None,
        normalized_query: Optional[str] = None,
        slots: Optional[Dict[str, Any]] = None,
        path_scores: Optional[Dict[str, Any]] = None,
        route: str = "",
        confidence: float = 0.0,
        degraded: bool = False,
        latency_ms_json: Any = None,
        kb_version: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> Optional[str]:
        """Insert a decision-log row (PII-redacted before write).

        Returns the query_id used (or generated).  Returns None when disabled
        or on failure (never raises).
        """
        if not self.enabled:
            return None
        qid = query_id or _new_query_id()
        try:
            # PII redaction BEFORE write: normalize + slots + path_scores.
            norm = redact_pii(normalized_query or "")
            slots_json = _dump_json(slots)
            path_json = _dump_json(path_scores)
            lat_json = _dump_json(latency_ms_json)
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    """INSERT INTO decision_logs
                        (query_id, session_id, normalized_query, slots,
                         path_scores, route, confidence, degraded,
                         latency_ms_json, kb_version, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        qid,
                        redact_pii(session_id) if session_id else None,
                        norm,
                        slots_json,
                        path_json,
                        redact_pii(route or "") if route else "",
                        float(confidence),
                        1 if degraded else 0,
                        lat_json,
                        redact_pii(kb_version) if kb_version else "unknown",
                        created_at or datetime.now(timezone.utc).isoformat(),
                    ),
                )
                conn.commit()
                return qid
            finally:
                conn.close()
        except Exception as e:  # pragma: no cover - defensive
            self.last_error = str(e)
            return None

    def recent(self, limit: int = 50) -> list:
        """Return the most recent decision rows (JSON fields parsed)."""
        if not self.enabled:
            return []
        try:
            conn = sqlite3.connect(self.db_path)
            try:
                ensure_decision_log_schema(conn)
                cur = conn.cursor()
                cur.execute(
                    "SELECT * FROM decision_logs ORDER BY id DESC LIMIT ?", (int(limit),)
                )
                cols = [d[0] for d in cur.description]
                out = []
                for row in cur.fetchall():
                    rec = dict(zip(cols, row))
                    for jc in ("slots", "path_scores", "latency_ms_json"):
                        if rec.get(jc):
                            try:
                                rec[jc] = json.loads(rec[jc])
                            except Exception:
                                pass
                    out.append(rec)
                return out
            finally:
                conn.close()
        except Exception as e:  # pragma: no cover
            self.last_error = str(e)
            return []


# Convenience default logger (lazy singleton bound to a path).
_default: Optional[DecisionLogger] = None


def get_decision_logger(db_path: Optional[str] = None) -> DecisionLogger:
    global _default
    if _default is None:
        _default = DecisionLogger(db_path or os.environ.get("MEDARIO_DECISION_LOG_DB", "data/processed/kb.sqlite"))
    return _default