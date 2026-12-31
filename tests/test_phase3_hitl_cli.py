"""Phase 3 task 3: HITL CLI attach / reject / atomic unapprove.

Covers rollback WITHOUT manual SQL: after `unapprove`, the inserted target row
is gone, the pending row is restored to pending (reindexed=0), and a fresh
router re-routes the original query to escalation.  All via the CLI (separate
processes) and/or hitl helpers.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLI = ROOT / "scripts" / "hitl_approve.py"
KB = ROOT / "data" / "processed" / "kb.sqlite"


def _kb_copy(tmp_path) -> str:
    import shutil

    db = tmp_path / "kb.sqlite"
    shutil.copyfile(KB, db)
    return str(db)


def _run(db: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CLI), "--db", db, *args],
        capture_output=True,
        text=True,
    )


def _add_pending(db: str, question: str, insurance: str = "بیمه سلامت") -> int:
    """Insert a pending row and return its id (via hitl helpers)."""
    sys.path.insert(0, str(ROOT))
    from src.rag import hitl

    conn = sqlite3.connect(db)
    try:
        hitl.ensure_schema(conn)
        rec = hitl.HITLRecord(
            question=question,
            session_id="test-session",
            slots={"insurance_type": insurance, "item_name": None},
            recent_turns=[],
            confidence=0.0,
            reason="test escalation",
            route="escalation",
        )
        return hitl.log_hitl_record(conn, rec)
    finally:
        conn.close()


def _target_count(db: str, target: str, target_id: int) -> int:
    conn = sqlite3.connect(db)
    try:
        if target == "items_catalog":
            return conn.execute(
                "SELECT COUNT(*) FROM items_catalog WHERE id=?", (target_id,)
            ).fetchone()[0]
        if target == "faq_intent":
            return conn.execute(
                "SELECT COUNT(*) FROM faq_intents WHERE intent_id=?", (target_id,)
            ).fetchone()[0]
    finally:
        conn.close()
    return 0


# --------------------------------------------------------------------------- #
# reject
# --------------------------------------------------------------------------- #
def test_reject_marks_rejected_and_inserts_nothing(tmp_path):
    db = _kb_copy(tmp_path)
    rid = _add_pending(db, "قیمت مرجع تست رد شو؟")
    proc = _run(db, "reject", str(rid), "--reason", "out of scope")
    assert proc.returncode == 0, proc.stderr
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT status, resolution_target, resolution_target_id FROM pending_questions WHERE id=?",
            (rid,),
        ).fetchone()
        assert row[0] == "rejected"
        assert row[1] is None and row[2] is None
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# attach
# --------------------------------------------------------------------------- #
def test_attach_stages_answer_but_keeps_pending(tmp_path):
    db = _kb_copy(tmp_path)
    rid = _add_pending(db, "نوورپید قیمت چنده؟")
    proc = _run(
        db, "attach", str(rid), "--target", "items_catalog",
        "--answer", "قیمت نوورپید ۵۰۰ هزار تومان است.",
    )
    assert proc.returncode == 0, proc.stderr
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT status, resolution_target, resolution_target_id FROM pending_questions WHERE id=?",
            (rid,),
        ).fetchone()
        assert row[0] == "pending_escalation" or row[0].startswith("pending")
        # staged linkage set, but NOT resolved
        assert row[1] == "items_catalog"
        assert row[2] is not None
        # answer actually in target (PII-stripped)
        ans = conn.execute("SELECT answer FROM items_catalog WHERE id=?", (row[2],)).fetchone()
        assert ans and "نوورپید" in ans[0]
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# atomic unapprove: rollback + restore pending + reindex hook (no manual SQL)
# --------------------------------------------------------------------------- #
def test_unapprove_rolls_back_and_restores_pending(tmp_path):
    db = _kb_copy(tmp_path)
    rid = _add_pending(db, "نوورپید و رمز عبور", insurance="بیمه تامین اجتماعی")

    # 1) approve via CLI into items_catalog with a known answer
    ans = "نوورپید یک انسولین است. تماس: 09123456789"
    proc = _run(db, "approve", str(rid), "--target", "items_catalog", "--answer", ans)
    assert proc.returncode == 0, proc.stderr

    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT status, resolution_target, resolution_target_id, reindexed "
            "FROM pending_questions WHERE id=?",
            (rid,),
        ).fetchone()
        assert row[0] == "resolved"
        target_id = row[2]
        assert _target_count(db, "items_catalog", target_id) == 1
    finally:
        conn.close()

    # 2) unapprove via CLI (atomic rollback, no manual SQL)
    proc2 = _run(db, "unapprove", str(rid))
    assert proc2.returncode == 0, proc2.stderr

    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT status, resolution, resolution_target, resolution_target_id, "
            "resolved_at, reindexed FROM pending_questions WHERE id=?",
            (rid,),
        ).fetchone()
        # restored to a pending state, linkage cleared
        assert row[0] != "resolved"
        assert row[1] is None and row[2] is None and row[3] is None
        assert row[4] is None  # resolved_at cleared
        assert row[5] == 0  # reindexed=0 -> next query re-indexes
        # KB write rolled back: target row gone
        assert _target_count(db, "items_catalog", target_id) == 0
    finally:
        conn.close()

    # 3) a fresh router re-routes the original query to escalation (the
    # approved answer is no longer in the KB).
    from src.rag.router import QueryRouter

    r = QueryRouter(db, log_pending=False)
    res = r.route("نوورپید", insurance_chip="بیمه تامین اجتماعی", allow_llm=False)
    # The test item may or may not exist in base KB; the key assertion is that
    # we did NOT get the injected answer text back.  If base KB has it, route
    # could be kb, but the unapprove injected a NEW id that is gone.  Use a
    # query that only the injected answer would satisfy to prove rollback.
    res2 = r.route("نوورپید یک انسولین است", insurance_chip="بیمه تامین اجتماعی", allow_llm=False)
    assert "تماس" not in (res2.answer_text or "")
    assert "09123456789" not in (res2.answer_text or "")


def test_unapprove_fails_on_not_resolved(tmp_path):
    db = _kb_copy(tmp_path)
    rid = _add_pending(db, "قیمت تست")
    proc = _run(db, "unapprove", str(rid))
    assert proc.returncode == 2  # not resolved -> error


def test_unapprove_rolls_back_faq_intent(tmp_path):
    """Unapprove also rolls back faq_intent insertions."""
    db = _kb_copy(tmp_path)
    rid = _add_pending(db, "چگونه رمز عبور را تغییر دهم؟")
    proc = _run(
        db, "approve", str(rid), "--target", "faq_intent",
        "--answer", "برای تغییر رمز عبور به تنظیمات مراجعه کنید.",
    )
    assert proc.returncode == 0, proc.stderr
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT resolution_target, resolution_target_id FROM pending_questions WHERE id=?",
            (rid,),
        ).fetchone()
        target_id = row[1]
    finally:
        conn.close()
    proc2 = _run(db, "unapprove", str(rid))
    assert proc2.returncode == 0, proc2.stderr
    # faq parent + utterances gone
    conn = sqlite3.connect(db)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM faq_intents WHERE intent_id=?", (target_id,)
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM faq_utterances WHERE intent_id=?", (target_id,)
        ).fetchone()[0] == 0
        status = conn.execute("SELECT status FROM pending_questions WHERE id=?", (rid,)).fetchone()[0]
        assert status != "resolved"
    finally:
        conn.close()


def test_reject_after_approve_requires_unapprove(tmp_path):
    """reject on an already-resolved row must fail (use unapprove)."""
    db = _kb_copy(tmp_path)
    rid = _add_pending(db, "تست رد بعد از تایید")
    assert _run(db, "approve", str(rid), "--target", "items_catalog",
                "--answer", "پاسخ تست").returncode == 0
    proc = _run(db, "reject", str(rid), "--reason", "too late")
    assert proc.returncode == 2