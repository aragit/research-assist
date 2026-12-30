#!/usr/bin/env python3
"""Multi-turn session store for the Medario QA bot.

A lightweight SQLite-backed session store keyed by ``session_id`` (already
generated on escalation).  Each session stores:

* the last ``MAX_TURNS`` (default 10) conversation turns as ``{role, content}``
* extracted slots: ``insurance_type``, ``item_name``, ``last_route``,
  ``last_confidence`` (plus any extra slots)
* ``updated_at``

The router uses this to (a) inherit the session's ``insurance_type`` when the
current message does not name one, and (b) attach recent turns + slots to
escalation records so a human sees the full context.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

MAX_TURNS = 10  # keep last 10 turns


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_sessions_schema(conn: sqlite3.Connection) -> None:
    """Create the ``sessions`` table if it doesn't exist (idempotent)."""
    conn.execute(
        """CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            turns TEXT NOT NULL DEFAULT '[]',          -- JSON list of {role, content}
            slots TEXT NOT NULL DEFAULT '{}',          -- JSON dict
            last_route TEXT,
            last_confidence REAL,
            turn_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )"""
    )
    conn.commit()


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    ensure_sessions_schema(conn)
    return conn


def new_session_id() -> str:
    """Return a fresh session id (UUID4 hex)."""
    return uuid.uuid4().hex


def _default_slots() -> Dict[str, Any]:
    return {"insurance_type": None, "item_name": None, "last_route": None, "last_confidence": None}


def load_session(db_path: str, session_id: Optional[str]) -> Dict[str, Any]:
    """Load a session (or create it if missing).

    Returns a dict with keys: session_id, turns (list), slots (dict),
    last_route, last_confidence, turn_count, updated_at.
    """
    if not session_id:
        session_id = new_session_id()
    conn = _connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT session_id, turns, slots, last_route, last_confidence, "
            "turn_count, created_at, updated_at FROM sessions WHERE session_id = ?",
            (session_id,),
        )
        row = cur.fetchone()
        if row is None:
            now = _now_iso()
            cur.execute(
                """INSERT INTO sessions
                    (session_id, turns, slots, last_route, last_confidence,
                     turn_count, created_at, updated_at)
                   VALUES (?, '[]', '{}', NULL, NULL, 0, ?, ?)""",
                (session_id, now, now),
            )
            conn.commit()
            return {
                "session_id": session_id,
                "turns": [],
                "slots": _default_slots(),
                "last_route": None,
                "last_confidence": None,
                "turn_count": 0,
                "created_at": now,
                "updated_at": now,
            }
        sid, turns_json, slots_json, last_route, last_conf, turn_count, created_at, updated_at = row
        try:
            turns = json.loads(turns_json or "[]")
        except Exception:
            turns = []
        try:
            slots = json.loads(slots_json or "{}")
        except Exception:
            slots = _default_slots()
        # Merge in default slot keys so callers can rely on their presence.
        merged = _default_slots()
        merged.update(slots or {})
        return {
            "session_id": sid,
            "turns": turns,
            "slots": merged,
            "last_route": last_route,
            "last_confidence": last_conf,
            "turn_count": turn_count or 0,
            "created_at": created_at,
            "updated_at": updated_at,
        }
    finally:
        conn.close()


def _append_turn(turns: List[Dict[str, str]], role: str, content: str) -> List[Dict[str, str]]:
    turns = list(turns or [])
    turns.append({"role": role, "content": content})
    # Keep the last MAX_TURNS turns.
    if len(turns) > MAX_TURNS:
        turns = turns[-MAX_TURNS:]
    return turns


def save_turn(
    db_path: str,
    session_id: str,
    *,
    user_message: str,
    assistant_reply: str,
    slots: Optional[Dict[str, Any]] = None,
    last_route: Optional[str] = None,
    last_confidence: Optional[float] = None,
) -> Dict[str, Any]:
    """Append a user/assistant exchange to a session and persist updated slots.

    Loads the current session, appends the two turns (user then assistant),
    merges the provided slots (overriding known keys), updates last_route /
    last_confidence, and writes back.  Returns the updated session dict.
    """
    sess = load_session(db_path, session_id)
    turns = _append_turn(sess.get("turns") or [], "user", user_message)
    turns = _append_turn(turns, "assistant", assistant_reply)

    new_slots = dict(sess.get("slots") or _default_slots())
    if slots:
        # Merge provided slots; only override non-None values.
        for k, v in slots.items():
            if v is not None:
                new_slots[k] = v

    now = _now_iso()
    conn = _connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """UPDATE sessions
               SET turns=?, slots=?, last_route=?, last_confidence=?,
                   turn_count=?, updated_at=?
               WHERE session_id=?""",
            (
                json.dumps(turns, ensure_ascii=False),
                json.dumps(new_slots, ensure_ascii=False),
                last_route if last_route is not None else new_slots.get("last_route"),
                last_confidence if last_confidence is not None else new_slots.get("last_confidence"),
                len(turns),
                now,
                session_id,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    sess["turns"] = turns
    sess["slots"] = new_slots
    sess["last_route"] = last_route if last_route is not None else new_slots.get("last_route")
    sess["last_confidence"] = last_confidence if last_confidence is not None else new_slots.get("last_confidence")
    sess["turn_count"] = len(turns)
    sess["updated_at"] = now
    return sess


def get_turns(db_path: str, session_id: str, limit: Optional[int] = None) -> List[Dict[str, str]]:
    """Return the stored turns (optionally limited to the last ``limit``)."""
    sess = load_session(db_path, session_id)
    turns = sess.get("turns") or []
    if limit is not None:
        turns = turns[-limit:]
    return turns


def get_slots(db_path: str, session_id: str) -> Dict[str, Any]:
    """Return the session's slots dict (with defaults merged)."""
    sess = load_session(db_path, session_id)
    return sess.get("slots") or _default_slots()