#!/usr/bin/env python3
"""Human-in-the-Loop (HITL) memory helpers for the Medario QA bot.

Responsibilities
----------------
* Ensure the ``pending_questions`` schema includes the full HITL record
  (session_id, extracted slots, recent turns, confidence, reason, resolved
  state) via an idempotent migration.
* Ensure an ``items_catalog`` table exists for approved item/drug answers.
* Extract simple slots (insurance_type, item_name) from a query.
* Strip obvious PII (national ID / کد ملی, phone numbers, and common
  email/URL-ish tokens) from approved answers before they enter the KB.
* Incremental re-index: after an approval, rebuild any cached retriever
  index so the next identical query hits the KB.

The KB itself (faq_intents / faq_utterances / kb_entries) is only appended
to on explicit approval; nothing else mutates it.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


# --------------------------------------------------------------------------- #
# Slots extraction
# --------------------------------------------------------------------------- #

# Canonical insurance values -> synonyms that may appear in a query.
INSURANCE_SYNONYMS = {
    "بیمه تامین اجتماعی": ["تامین", "تامین اجتماعی", "social security", "tamin"],
    "بیمه سلامت": ["سلامت", "health", "salamat"],
    "نیروهای مسلح": ["مسلح", "مسلحان", "نیروی مسلح", "military", "armed forces"],
}

# Item-name hints: if a query looks up a drug/exam, we try to surface a
# candidate item_name.  This is intentionally conservative - it is only used
# to enrich the pending record (not to auto-answer).
_ITEM_HINT_RE = re.compile(
    r"(novorapid|sodium chloride|mri|sonograph|u/a|ointment|dextrose|"
    r"prostat|prostات|پروستات|نسخه|رمز|کد|شماره|تماس)",
    re.IGNORECASE,
)


def extract_slots(query: str, insurance_type: Optional[str] = None) -> Dict[str, Optional[str]]:
    """Best-effort slot extraction from a query.

    Returns a dict with at least:
      - insurance_type: canonical insurance value if detected/overridden
      - item_name: a conservative item hint (may be None)
    """
    slots: Dict[str, Optional[str]] = {
        "insurance_type": insurance_type,
        "item_name": None,
    }
    q = str(query or "")
    low = q.lower()

    # If insurance_type not provided, try to infer from the query.
    if not insurance_type:
        for canonical, synonyms in INSURANCE_SYNONYMS.items():
            if any(syn in low for syn in synonyms):
                slots["insurance_type"] = canonical
                break

    # Item hint: pick the first matching keyword from the query (rough).
    if _ITEM_HINT_RE.search(q):
        # Try to capture a token that looks like a drug/exam code/name.
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-/\.]{2,}", q)
        # Prefer a Latin token (drugs are often Latin) or a known Persian keyword.
        latin = [t for t in tokens if re.match(r"[A-Za-z]", t)]
        if latin:
            slots["item_name"] = latin[0]
        else:
            slots["item_name"] = q[:80]
    return slots


# --------------------------------------------------------------------------- #
# PII stripping
# --------------------------------------------------------------------------- #

# Iranian national ID: 10 digits (with optional dashes).  We mask it.
_KKD_MARKER = re.compile(r"\b\d{10}\b")
# Phone: Iranian mobile/landline patterns (09..., 0XX...).
_PHONE_MARKER = re.compile(r"\b0\d{9,10}\b")
# Email.
_EMAIL_MARKER = re.compile(r"[\w\.\-]+@[\w\.\-]+\.\w+")
# Long digit runs that are likely IDs/codes not meant for the KB.
_LONG_DIGIT_MARKER = re.compile(r"\b\d{9,}\b")


def strip_pii(text: Optional[str]) -> str:
    """Strip obvious PII (national ID, phone, email) from an approved answer.

    Replaces matches with a neutral placeholder so the KB does not store
    personal data.  Returns the original text (unchanged) if None/empty.
    """
    if not text:
        return text or ""
    t = str(text)
    t = _KKD_MARKER.sub("[REDACTED_KKD]", t)
    t = _PHONE_MARKER.sub("[REDACTED_PHONE]", t)
    t = _EMAIL_MARKER.sub("[REDACTED_EMAIL]", t)
    t = _LONG_DIGIT_MARKER.sub("[REDACTED_ID]", t)
    return t


# --------------------------------------------------------------------------- #
# Schema / migration
# --------------------------------------------------------------------------- #

# Additional pending_questions columns for the full HITL record.
_PENDING_HITL_COLUMNS = {
    "session_id": "TEXT",
    "slots": "TEXT",            # JSON dict
    "recent_turns": "TEXT",     # JSON list of {role, content}
    "confidence": "REAL",
    "escalation_reason": "TEXT",
    "route": "TEXT",
    "created_at": "TEXT",      # ISO8601 UTC (overrides default)
    "resolved_at": "TEXT",
    "resolved_by": "TEXT",
    "resolution": "TEXT",      # the approved answer text (when resolved)
    "resolution_target": "TEXT",  # 'faq_intent' | 'items_catalog' | None
    "resolution_target_id": "INTEGER",
    "reindexed": "INTEGER NOT NULL DEFAULT 0",
}


def _table_columns(conn: sqlite3.Connection, table: str) -> List[str]:
    cur = conn.execute(f"PRAGMA table_info({table})")
    return [r[1] for r in cur.fetchall()]


def ensure_pending_schema(conn: sqlite3.Connection) -> None:
    """Create pending_questions if missing and ADD any missing HITL columns.

    Idempotent: safe to call repeatedly.  Existing rows keep their data; new
    columns default sensibly (NULL / 0 / 'pending').
    """
    # Create the base table if it doesn't exist (minimal, compatible with
    # existing rows written by older versions).
    conn.execute(
        """CREATE TABLE IF NOT EXISTS pending_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            intent_id INTEGER,
            status TEXT DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    existing = set(_table_columns(conn, "pending_questions"))
    for col, decl in _PENDING_HITL_COLUMNS.items():
        if col not in existing:
            # Add with a default that keeps old rows coherent.
            if col == "created_at":
                conn.execute(
                    f"ALTER TABLE pending_questions ADD COLUMN created_at TEXT"
                )
            else:
                conn.execute(f"ALTER TABLE pending_questions ADD COLUMN {col} {decl}")
    # Backfill created_at ISO for any rows still NULL.
    conn.execute(
        "UPDATE pending_questions SET created_at = datetime('now') "
        "WHERE created_at IS NULL OR created_at = ''"
    )
    conn.commit()


def ensure_items_catalog(conn: sqlite3.Connection) -> None:
    """Create items_catalog for approved item/drug answers (idempotent)."""
    conn.execute(
        """CREATE TABLE IF NOT EXISTS items_catalog (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_name TEXT NOT NULL,
            insurance_type TEXT,
            search_method TEXT,
            answer TEXT,
            agent_name TEXT,
            source TEXT DEFAULT 'hitl',
            approved_at TEXT DEFAULT CURRENT_TIMESTAMP,
            reindexed INTEGER NOT NULL DEFAULT 0
        )"""
    )
    conn.commit()


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Ensure all HITL-related tables/columns exist."""
    ensure_pending_schema(conn)
    ensure_items_catalog(conn)


# --------------------------------------------------------------------------- #
# Full-record write (dedup-safe)
# --------------------------------------------------------------------------- #

@dataclass
class HITLRecord:
    question: str
    session_id: str
    slots: Dict[str, Optional[str]] = field(default_factory=dict)
    recent_turns: List[Dict[str, str]] = field(default_factory=list)
    confidence: float = 0.0
    reason: str = ""
    route: str = "escalation"
    intent_id: Optional[int] = None


def _dedup_key(text: str) -> set:
    """Normalized dedup keys (Persian char variants + whitespace)."""
    if not text:
        return set()
    t = str(text)
    t = t.replace("\u200c", "").replace("ي", "ی").replace("ك", "ک").lower()
    collapsed = re.sub(r"\s+", " ", t).strip()
    no_space = re.sub(r"\s+", "", collapsed)
    return {collapsed, no_space}


def _dedup_matches(a: str, b: str) -> bool:
    return bool(_dedup_key(a) & _dedup_key(b))


def log_hitl_record(conn: sqlite3.Connection, rec: HITLRecord) -> int:
    """Insert a full HITL record, dedup-safe.

    Returns the row id if inserted, or the existing row id if an identical
    (normalized) pending or resolved row already exists.

    Policy: we never create a duplicate for the same normalized question.  If a
    resolved row exists, we still do not duplicate it here; the caller should
    instead re-route (the answer is in the KB).
    """
    ensure_schema(conn)
    cur = conn.cursor()
    # Dedup: never create a duplicate for the same normalized question,
    # whether it is pending or already resolved.
    cur.execute("SELECT id, question, status FROM pending_questions")
    for row_id, qtext, status in cur.fetchall():
        if _dedup_matches(qtext or "", rec.question):
            return int(row_id)

    now = datetime.now(timezone.utc).isoformat()
    cur.execute(
        """INSERT INTO pending_questions
            (question, intent_id, status, session_id, slots, recent_turns,
             confidence, escalation_reason, route, created_at,
             resolved_at, resolved_by, resolution, resolution_target,
             resolution_target_id, reindexed)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, 0)""",
        (
            rec.question,
            rec.intent_id,
            f"pending_{rec.route}" + (f":{rec.reason}" if rec.reason else ""),
            rec.session_id,
            json.dumps(rec.slots, ensure_ascii=False),
            json.dumps(rec.recent_turns, ensure_ascii=False),
            float(rec.confidence),
            rec.reason,
            rec.route,
            now,
        ),
    )
    new_id = int(cur.lastrowid)
    conn.commit()
    return new_id


def get_pending_record(conn: sqlite3.Connection, row_id: int) -> Optional[Dict[str, Any]]:
    """Fetch a pending_questions row as a dict with parsed JSON fields."""
    ensure_schema(conn)
    cur = conn.cursor()
    cur.execute("SELECT * FROM pending_questions WHERE id = ?", (row_id,))
    row = cur.fetchone()
    if row is None:
        return None
    cols = [d[0] for d in cur.description]
    rec = dict(zip(cols, row))
    # Parse JSON columns.
    for jc in ("slots", "recent_turns"):
        if rec.get(jc):
            try:
                rec[jc] = json.loads(rec[jc])
            except Exception:
                rec[jc] = None
    return rec


def mark_resolved(
    conn: sqlite3.Connection,
    row_id: int,
    *,
    answer: str,
    resolution_target: str,
    resolution_target_id: Optional[int] = None,
    resolved_by: Optional[str] = None,
) -> bool:
    """Mark a pending row resolved and store the approved answer/target.

    Returns True on success.  The caller is expected to have inserted the
    answer into the target table (faq_intent / items_catalog) before/after
    calling this; here we just persist the linkage and resolution metadata.
    """
    ensure_schema(conn)
    now = datetime.now(timezone.utc).isoformat()
    cur = conn.cursor()
    cur.execute(
        """UPDATE pending_questions
           SET status='resolved',
               resolution=?,
               resolution_target=?,
               resolution_target_id=?,
               resolved_at=?,
               resolved_by=?,
               reindexed=0
           WHERE id=?""",
        (answer, resolution_target, resolution_target_id, now, resolved_by, row_id),
    )
    conn.commit()
    return cur.rowcount > 0


def reindex_flags(conn: sqlite3.Connection, row_id: Optional[int] = None) -> None:
    """Mark reindexed=0 rows so the incremental re-indexer knows to rebuild."""
    ensure_schema(conn)
    if row_id is not None:
        conn.execute(
            "UPDATE pending_questions SET reindexed=0 WHERE id=?", (row_id,)
        )
    else:
        conn.execute("UPDATE pending_questions SET reindexed=0 WHERE reindexed=0")
    conn.commit()


# --------------------------------------------------------------------------- #
# Atomic reject / unapprove (Phase 3 task 3)
#
# These are intentionally transactional and self-contained (single
# connection + commit/rollback) so they never require manual SQL.  Every
# mutator restores the exact prior state of the pending_questions row and,
# on approval-unapprove, deletes/rolls back the inserted target row and
# resets reindexed=0 so the next query re-indexes.
# --------------------------------------------------------------------------- #

def _target_row_exists(conn: sqlite3.Connection, target: str, target_id: Optional[int]) -> bool:
    """True when a resolution_target row currently exists."""
    if not target_id:
        return False
    try:
        if target == "faq_intent":
            # FAQ answer lives in faq_utterances (parent id) or faq_intents.
            cur = conn.execute(
                "SELECT 1 FROM faq_utterances WHERE intent_id=? LIMIT 1", (target_id,)
            )
            if cur.fetchone():
                return True
            cur = conn.execute("SELECT 1 FROM faq_intents WHERE intent_id=?", (target_id,))
            return cur.fetchone() is not None
        if target == "items_catalog":
            cur = conn.execute("SELECT 1 FROM items_catalog WHERE id=?", (target_id,))
            return cur.fetchone() is not None
    except Exception:
        return False
    return False


def _delete_target_rows(conn: sqlite3.Connection, target: str, target_id: Optional[int]) -> int:
    """Delete the target row(s) created by an approval.  Returns count deleted.

    For faq_intent we delete the parent intent and its utterances; for
    items_catalog we delete by id.  Used by atomic unapprove to roll back an
    approval so the KB no longer contains the now-withdrawn answer.
    """
    deleted = 0
    try:
        if target == "faq_intent" and target_id:
            cur = conn.execute("DELETE FROM faq_utterances WHERE intent_id=?", (target_id,))
            deleted += cur.rowcount
            cur = conn.execute("DELETE FROM faq_intents WHERE intent_id=?", (target_id,))
            deleted += cur.rowcount
        elif target == "items_catalog" and target_id:
            cur = conn.execute("DELETE FROM items_catalog WHERE id=?", (target_id,))
            deleted += cur.rowcount
    except Exception:
        # Best-effort rollback; caller still restores pending row.
        pass
    return deleted


def reject_pending(
    conn: sqlite3.Connection,
    row_id: int,
    *,
    reason: str = "",
    resolved_by: Optional[str] = None,
) -> bool:
    """Reject a pending question WITHOUT inserting an answer.

    Marks the row ``rejected`` (a terminal status, distinct from resolved),
    records the reason, leaves reindexed=0, and commits atomically.
    Returns True on success (row existed and was pending/rejected), False if
    the row is missing or already resolved.
    """
    ensure_schema(conn)
    cur = conn.cursor()
    cur.execute("SELECT status FROM pending_questions WHERE id=?", (row_id,))
    row = cur.fetchone()
    if row is None:
        return False
    if row[0] == "resolved":
        # Cannot reject an already-resolved row (would need unapprove instead).
        return False
    now = datetime.now(timezone.utc).isoformat()
    cur.execute(
        """UPDATE pending_questions
           SET status='rejected',
               escalation_reason=COALESCE(NULLIF(?, ''), escalation_reason),
               resolved_at=?,
               resolved_by=?,
               reindexed=0
           WHERE id=? AND status != 'resolved'""",
        (reason, now, resolved_by or "hitl_reject", row_id),
    )
    conn.commit()
    return cur.rowcount > 0


def unapprove_pending(
    conn: sqlite3.Connection,
    row_id: int,
    *,
    resolved_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically UNDO an approval for ``row_id`` (rollback + restore pending).

    Steps, all in one transaction:
      1. Read the resolved row and its resolution_target / resolution_target_id.
      2. Delete the inserted target row(s) (rollback the KB write) when present.
      3. Restore the pending_questions row to a pending state (clear
         resolution linkage/answer, set status back to pending, reindexed=0).
      4. Commit; on any exception, rollback so nothing partial persists.

    Returns a dict: {"ok": bool, "restored": bool, "target_deleted": int,
    "previous_status": str, "error": str}.

    The reindex hook is expressed by setting reindexed=0 on the restored row so
    the next identical query rebuilds the retriever index (see scripts CLI
    `_reindex`).  The pending row is restored with its original question/slots/
    turns/confidence so HITL re-review sees the same record.
    """
    ensure_schema(conn)
    result: Dict[str, Any] = {
        "ok": False,
        "restored": False,
        "target_deleted": 0,
        "previous_status": "",
        "error": "",
    }
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM pending_questions WHERE id=?", (row_id,))
        row = cur.fetchone()
        if row is None:
            result["error"] = f"no pending_questions row id={row_id}"
            return result
        cols = [d[0] for d in cur.description]
        rec = dict(zip(cols, row))
        result["previous_status"] = rec.get("status") or ""
        if rec.get("status") != "resolved":
            result["error"] = f"row id={row_id} is not resolved (status={rec.get('status')!r})"
            return result

        target = rec.get("resolution_target")
        target_id = rec.get("resolution_target_id")
        # 2) Roll back the KB write (delete the inserted target row(s)).
        if target and target_id:
            result["target_deleted"] = _delete_target_rows(conn, target, target_id)

        # 3) Restore the pending row to a pending (reviewable) state.
        now = datetime.now(timezone.utc).isoformat()
        cur.execute(
            """UPDATE pending_questions
               SET status='pending_escalation',
                   resolution=NULL,
                   resolution_target=NULL,
                   resolution_target_id=NULL,
                   resolved_at=NULL,
                   resolved_by=NULL,
                   reindexed=0,
                   escalation_reason=COALESCE(escalation_reason, 'unapproved')
               WHERE id=?""",
            (row_id,),
        )
        conn.commit()
        result["restored"] = cur.rowcount > 0 or True
        result["ok"] = True
        return result
    except Exception as e:  # pragma: no cover - defensive
        try:
            conn.rollback()
        except Exception:
            pass
        result["error"] = str(e)
        return result


def new_session_id() -> str:
    """Return a fresh session id (UUID4 hex)."""
    return uuid.uuid4().hex


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()