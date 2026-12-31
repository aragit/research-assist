"""Phase 3 task 4: structured decision_logs with PII redaction before write.

Verifies the decision_logs table schema, that every required field is written,
that PII (phone / national ID) is redacted in normalized_query/slots BEFORE the
insert, and that degraded/route/confidence are captured.  Logging failures must
never break routing.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KB = ROOT / "data" / "processed" / "kb.sqlite"


def _kb_copy(tmp_path) -> str:
    import shutil

    db = tmp_path / "kb.sqlite"
    shutil.copyfile(KB, db)
    return str(db)


def _columns(db: str) -> set:
    conn = sqlite3.connect(db)
    try:
        return {r[1] for r in conn.execute("PRAGMA table_info(decision_logs)")}
    finally:
        conn.close()


def test_decision_log_schema_and_fields(tmp_path):
    from src.rag.decision_log import DecisionLogger

    db = _kb_copy(tmp_path)
    dl = DecisionLogger(db)
    qid = dl.log(
        query_id="q-123",
        session_id="sess-1",
        normalized_query="نوورپید قیمت چنده؟",
        slots={"insurance_type": "بیمه سلامت", "item_name": "novorapid"},
        path_scores={"kb_band": "authoritative", "n_sources": 1},
        route="kb",
        confidence=0.93,
        degraded=False,
        latency_ms_json={"route_ms": 42, "confidence": 0.93},
        kb_version="kb_entries=296|faq_intents=0|faq_utterances=0",
    )
    assert qid == "q-123"
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT query_id, session_id, normalized_query, slots, path_scores, "
            "route, confidence, degraded, latency_ms_json, kb_version "
            "FROM decision_logs WHERE query_id='q-123'"
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    _qid, sid, nq, slots, paths, route, conf, degraded, lat, kbver = row
    assert sid == "sess-1"
    assert nq == "نوورپید قیمت چنده؟"
    assert json.loads(slots)["insurance_type"] == "بیمه سلامت"
    assert json.loads(paths)["kb_band"] == "authoritative"
    assert route == "kb"
    assert abs(conf - 0.93) < 1e-9
    assert degraded == 0
    assert json.loads(lat)["route_ms"] == 42
    assert "kb_entries=" in kbver


def test_decision_log_pii_redacted_before_write(tmp_path):
    """PII in the normalized query and slots must be redacted in the stored row."""
    from src.rag.decision_log import DecisionLogger

    db = _kb_copy(tmp_path)
    dl = DecisionLogger(db)
    dl.log(
        query_id="q-pii",
        session_id="sess-pii",
        normalized_query="تماس 09123456789 کد ملی 0012345678 برای نوورپید",
        slots={"insurance_type": "بیمه سلامت", "phone": "09123456789"},
        path_scores={"note": "patient 0012345678"},
        route="escalation",
        confidence=0.0,
        degraded=False,
    )
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT normalized_query, slots, path_scores FROM decision_logs WHERE query_id='q-pii'"
        ).fetchone()
    finally:
        conn.close()
    nq, slots, paths = row
    # raw PII must not appear in ANY stored text field
    for field in (nq, slots, paths):
        assert "09123456789" not in field
        assert "0012345678" not in field
    assert "[REDACTED_PHONE]" in nq
    assert "[REDACTED_KKD]" in nq


def test_decision_log_degraded_flag_and_defaults(tmp_path):
    from src.rag.decision_log import DecisionLogger

    db = _kb_copy(tmp_path)
    dl = DecisionLogger(db)
    qid = dl.log(
        query_id="q-deg",
        normalized_query="چیزی نامعلوم",
        route="escalation",
        confidence=0.0,
        degraded=True,
    )
    assert qid == "q-deg"
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT route, confidence, degraded, slots, path_scores, latency_ms_json, kb_version "
            "FROM decision_logs WHERE query_id='q-deg'"
        ).fetchone()
    finally:
        conn.close()
    _route, conf, degraded, slots, paths, lat, kbver = row
    assert degraded == 1
    assert conf == 0.0
    assert slots is None and paths is None and lat is None  # None -> NULL
    assert kbver is not None


def test_decision_log_failure_does_not_raise(tmp_path):
    from src.rag.decision_log import DecisionLogger

    # Point at a path that is a directory -> connect/insert fails.
    bad = str(tmp_path)  # directory, not a file
    dl = DecisionLogger(bad)
    # Must not raise; returns None and records last_error.
    qid = dl.log(query_id="q-x", normalized_query="test", route="kb")
    assert qid is None
    assert dl.last_error is not None


def test_router_logs_decision_to_decision_logs(tmp_path):
    """QueryRouter with a decision_logger writes a redacted decision row."""
    from src.rag.decision_log import DecisionLogger
    from src.rag.router import QueryRouter

    db = _kb_copy(tmp_path)
    dl = DecisionLogger(db)
    r = QueryRouter(db, log_pending=False, decision_logger=dl)
    res = r.route(
        "تماس 09123456789 نوبت نوورپید چنده؟",
        insurance_chip="بیمه سلامت",
        allow_llm=False,
    )
    # A decision row must exist for this route.
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(
            "SELECT normalized_query, route, confidence, degraded FROM decision_logs"
        ).fetchall()
    finally:
        conn.close()
    assert rows, "expected at least one decision_log row"
    nq, route, conf, degraded = rows[-1]
    # PII redacted in the logged normalized query.
    assert "09123456789" not in nq
    assert route == res.route
    assert abs(conf - res.confidence) < 1e-9
    assert bool(degraded) == bool(res.degraded_fallback)


def test_router_without_logger_still_routes(tmp_path):
    """No decision logger -> routing unaffected (logging is optional)."""
    from src.rag.router import QueryRouter

    db = _kb_copy(tmp_path)
    r = QueryRouter(db, log_pending=False)
    res = r.route("novorapid", insurance_chip="بیمه تامین اجتماعی", allow_llm=False)
    assert res.route in ("kb", "faq", "escalation")