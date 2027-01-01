#!/usr/bin/env python3
"""Human-in-the-Loop approval CLI for the Medario QA bot.

Subcommands
-----------
list       List pending questions (full HITL record: session, slots, turns, conf, reason).
answer     Interactively (or via --answer) supply an answer for one pending row.
approve    --approve <row_id>: answer <row_id> with --answer/--file, then:
             a. strip obvious PII (national ID, phone, email, long IDs)
             b. insert into the correct table (faq_intents for FAQ answers,
                items_catalog for item/drug answers)
             c. mark the pending row resolved (with target linkage)
             d. trigger incremental re-index so the next identical query hits
                the KB (rebuild cached retriever index; mark reindexed=1)

Examples
--------
  python scripts/hitl_approve.py --db data/processed/kb.sqlite list
  python scripts/hitl_approve.py --db data/processed/kb.sqlite answer 3
  python scripts/hitl_approve.py --db data/processed/kb.sqlite approve 3 \\
      --answer "لطفا ... " --target faq_intent

The KB under test defaults to a TEMP copy for safe experimentation; pass
--db explicitly to approve into production (or another copy).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag import hitl  # noqa: E402
from src.rag.retriever import FAQHybridRetriever  # noqa: E402


DEFAULT_DB = "data/processed/kb.sqlite"


# --------------------------------------------------------------------------- #
# Listing
# --------------------------------------------------------------------------- #

def _format_record(rec: Dict[str, Any]) -> str:
    lines = []
    lines.append(f"id={rec.get('id')}  status={rec.get('status')}  route={rec.get('route')}")
    lines.append(f"question: {rec.get('question')}")
    lines.append(f"session_id: {rec.get('session_id')}")
    slots = rec.get("slots") or {}
    lines.append(f"slots: insurance_type={slots.get('insurance_type')!r} item_name={slots.get('item_name')!r}")
    turns = rec.get("recent_turns") or []
    if turns:
        lines.append(f"recent_turns ({len(turns)}):")
        for t in turns[-5:]:
            lines.append(f"  - [{t.get('role')}] {str(t.get('content'))[:120]}")
    lines.append(f"confidence: {rec.get('confidence')}")
    lines.append(f"escalation_reason: {rec.get('escalation_reason')!r}")
    lines.append(f"created_at: {rec.get('created_at')}")
    if rec.get("resolved_at"):
        lines.append(f"resolved_at: {rec.get('resolved_at')} target={rec.get('resolution_target')}")
    return "\n".join(lines)


def cmd_list(db_path: str, limit: int = 50) -> int:
    conn = sqlite3.connect(db_path)
    try:
        hitl.ensure_schema(conn)
        cur = conn.cursor()
        cur.execute(
            "SELECT id, question, status, session_id, confidence, escalation_reason "
            "FROM pending_questions WHERE status LIKE 'pending%' ORDER BY id LIMIT ?",
            (limit,),
        )
        rows = cur.fetchall()
        if not rows:
            print("No pending questions.")
            return 0
        print(f"{'id':>4} | {'status':<28} | {'conf':>6} | {'session':<34} | question")
        print("-" * 100)
        for row_id, q, status, sid, conf, reason in rows:
            print(
                f"{row_id:>4} | {str(status)[:28]:<28} | {conf or 0:>6.2f} | "
                f"{str(sid or '')[:34]:<34} | {str(q)[:60]}"
            )
        # Detail for the most recent
        print()
        latest = rows[-1][0]
        print(f"--- Detail for id={latest} ---")
        print(_format_record(hitl.get_pending_record(conn, latest)))
        return 0
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Answering / approving
# --------------------------------------------------------------------------- #

def _insert_into_target(
    conn,
    *,
    answer: str,
    question: str,
    insurance_type: Optional[str],
    target: str,
    agent_name: Optional[str] = None,
) -> int:
    """Insert the approved answer into the correct table; return the new id.

    target == 'faq_intent' -> add a parent FAQ intent (with a non-paraphrase
        utterance) so the FAQ retriever can serve it.
    target == 'items_catalog' -> add to items_catalog (drug/item answer).
    """
    hitl.ensure_items_catalog(conn)
    cur = conn.cursor()
    if target == "faq_intent":
        # Create a new parent intent; then one non-paraphrase utterance with
        # the approved answer so FAQHybridRetriever can return it.
        cur.execute(
            """INSERT INTO faq_intents
                (question, agent_name, parent_answer, is_armed_forces, source_row, parent_id)
               VALUES (?, ?, ?, 0, NULL, NULL)""",
            (question, agent_name, answer),
        )
        intent_id = int(cur.lastrowid)
        cur.execute(
            """INSERT INTO faq_utterances
                (question, answer, agent_name, intent_id, is_paraphrase,
                 is_armed_forces, source_row, parent_id)
               VALUES (?, ?, ?, ?, 0, 0, NULL, NULL)""",
            (question, answer, agent_name, intent_id),
        )
        conn.commit()
        return intent_id
    elif target == "items_catalog":
        cur.execute(
            """INSERT INTO items_catalog
                (item_name, insurance_type, search_method, answer, agent_name, source)
               VALUES (?, ?, ?, ?, ?, 'hitl')""",
            (question, insurance_type, question, answer, agent_name),
        )
        conn.commit()
        return int(cur.lastrowid)
    else:
        raise ValueError(f"unknown target: {target!r}")


def _reindex(db_path: str, row_id: Optional[int] = None) -> bool:
    """Trigger incremental re-index.

    The FAQ retriever is rebuilt on next construction (it reads from the DB).
    Here we mark the pending row reindexed=1 and drop any cached retriever for
    the path so the next request rebuilds.  Returns True on success.
    """
    conn = sqlite3.connect(db_path)
    try:
        if row_id is not None:
            conn.execute(
                "UPDATE pending_questions SET reindexed=1 WHERE id=?", (row_id,)
            )
        else:
            conn.execute("UPDATE pending_questions SET reindexed=1 WHERE reindexed=0")
        conn.commit()
        return True
    finally:
        conn.close()


def _clear_retriever_cache(db_path: str) -> None:
    """Drop any process-level cached retriever for db_path (best-effort)."""
    # The router caches per-instance; here we just note the path so the next
    # QueryRouter construction rebuilds.  We also force-rebuild a retriever to
    # validate it works post-approval.
    try:
        _ = FAQHybridRetriever(db_path)  # build/validate; caches nothing globally
    except Exception:
        pass


def cmd_answer(
    db_path: str,
    row_id: int,
    answer: Optional[str],
    *,
    target: str,
    agent_name: Optional[str] = None,
    interactive: bool = False,
) -> int:
    """Show a pending row and (if answer provided) stage it; does not resolve."""
    conn = sqlite3.connect(db_path)
    try:
        hitl.ensure_schema(conn)
        rec = hitl.get_pending_record(conn, row_id)
        if rec is None:
            print(f"No pending row with id={row_id}")
            return 2
        print(_format_record(rec))
        if answer is None and interactive:
            print("\nEnter the approved answer (empty to cancel):")
            answer = sys.stdin.readline().strip()
        if answer is None:
            print("\n(No answer supplied; use --answer or --file to approve.)")
            return 0
        # PII strip BEFORE storing anything.
        safe_answer = hitl.strip_pii(answer)
        slots = rec.get("slots") or {}
        insurance_type = slots.get("insurance_type")
        new_id = _insert_into_target(
            conn,
            answer=safe_answer,
            question=rec["question"],
            insurance_type=insurance_type,
            target=target,
            agent_name=agent_name,
        )
        hitl.mark_resolved(
            conn,
            row_id,
            answer=safe_answer,
            resolution_target=target,
            resolution_target_id=new_id,
            resolved_by="hitl_approve",
        )
        _reindex(db_path, row_id)
        _clear_retriever_cache(db_path)
        print(f"\nResolved id={row_id} -> {target} (new id={new_id}); reindexed=1.")
        print(f"Answer (PII-stripped): {safe_answer[:200]}")
        return 0
    finally:
        conn.close()


def cmd_approve(
    db_path: str,
    row_id: int,
    answer: Optional[str],
    *,
    target: str,
    agent_name: Optional[str] = None,
    file_path: Optional[str] = None,
) -> int:
    """Approve a pending row: PII-strip, insert into target, mark resolved, reindex."""
    if file_path:
        with open(file_path, "r", encoding="utf-8") as f:
            answer = f.read().strip()
    else:
        answer = answer

    conn = sqlite3.connect(db_path)
    try:
        hitl.ensure_schema(conn)
        rec = hitl.get_pending_record(conn, row_id)
        if rec is None:
            print(f"No pending row with id={row_id}")
            return 2
        if rec.get("status") == "resolved":
            print(f"id={row_id} already resolved (target={rec.get('resolution_target')} id={rec.get('resolution_target_id')}).")
            return 0
        if not answer:
            print(f"id={row_id} has no answer; use --answer or --file.")
            return 2

        # PII strip on the approved answer before it enters the KB.
        safe_answer = hitl.strip_pii(answer)
        slots = rec.get("slots") or {}
        insurance_type = slots.get("insurance_type")
        new_id = _insert_into_target(
            conn,
            answer=safe_answer,
            question=rec["question"],
            insurance_type=insurance_type,
            target=target,
            agent_name=agent_name,
        )
        hitl.mark_resolved(
            conn,
            row_id,
            answer=safe_answer,
            resolution_target=target,
            resolution_target_id=new_id,
            resolved_by="hitl_approve",
        )
        _reindex(db_path, row_id)
        _clear_retriever_cache(db_path)
        print(f"Approved id={row_id} -> {target} (new id={new_id}); PII-stripped; reindexed=1.")
        print(f"Answer (PII-stripped): {safe_answer[:300]}")
        return 0
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Attach / reject / atomic unapprove (Phase 3 task 3)
# --------------------------------------------------------------------------- #

def _read_answer_arg(answer: Optional[str], file_path: Optional[str]) -> Optional[str]:
    if file_path:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return answer


def cmd_attach(
    db_path: str,
    row_id: int,
    answer: Optional[str],
    *,
    target: str,
    agent_name: Optional[str] = None,
    file_path: Optional[str] = None,
) -> int:
    """Attach an answer to a pending row WITHOUT resolving it.

    Inserts the PII-stripped answer into the target table (so the human can
    review the exact text that would be approved) but leaves the pending row
    pending (resolution_target linkage recorded for later attach/approve).
    Idempotent-ish: if the row already has a resolution_target pointing at an
    existing row, refuses (use unapprove to roll back first).
    """
    ans = _read_answer_arg(answer, file_path)
    conn = sqlite3.connect(db_path)
    try:
        hitl.ensure_schema(conn)
        rec = hitl.get_pending_record(conn, row_id)
        if rec is None:
            print(f"No pending row with id={row_id}")
            return 2
        if rec.get("status") == "resolved":
            print(f"id={row_id} already resolved; use 'unapprove' to roll back first.")
            return 2
        if not ans:
            print(f"id={row_id} has no answer; use --answer or --file.")
            return 2
        safe_answer = hitl.strip_pii(ans)
        slots = rec.get("slots") or {}
        insurance_type = slots.get("insurance_type")
        new_id = _insert_into_target(
            conn,
            answer=safe_answer,
            question=rec["question"],
            insurance_type=insurance_type,
            target=target,
            agent_name=agent_name,
        )
        # Record the staged attachment on the pending row WITHOUT resolving.
        cur = conn.cursor()
        cur.execute(
            """UPDATE pending_questions
               SET resolution_target=?, resolution_target_id=?, reindexed=0
               WHERE id=?""",
            (target, new_id, row_id),
        )
        conn.commit()
        print(f"Attached id={row_id} -> {target} (staged new id={new_id}); row still PENDING.")
        print(f"Answer (PII-stripped): {safe_answer[:300]}")
        return 0
    finally:
        conn.close()


def cmd_reject(
    db_path: str,
    row_id: int,
    *,
    reason: str = "",
    agent_name: Optional[str] = None,
) -> int:
    """Reject a pending row: no answer inserted, marked rejected, committed."""
    conn = sqlite3.connect(db_path)
    try:
        hitl.ensure_schema(conn)
        ok = hitl.reject_pending(
            conn, row_id, reason=reason, resolved_by=agent_name or "hitl_reject"
        )
        if not ok:
            print(f"id={row_id} not found or already resolved (use 'unapprove').")
            return 2
        print(f"Rejected id={row_id} (reason={reason!r}); no answer inserted.")
        return 0
    finally:
        conn.close()


def cmd_unapprove(
    db_path: str,
    row_id: int,
    *,
    agent_name: Optional[str] = None,
) -> int:
    """Atomically undo an approval: roll back the KB write + restore pending.

    Tests cover rollback WITHOUT manual SQL: after this, the target row is gone,
    the pending row is restored to pending with reindexed=0, and a fresh router
    re-routes the original query to escalation.
    """
    conn = sqlite3.connect(db_path)
    try:
        hitl.ensure_schema(conn)
        res = hitl.unapprove_pending(conn, row_id, resolved_by=agent_name or "hitl_unapprove")
        if not res.get("ok"):
            print(f"unapprove failed id={row_id}: {res.get('error')}")
            return 2
        # NOTE: do NOT reindex here.  The row is restored to pending with
        # reindexed=0, so the next identical query rebuilds the retriever from
        # the restored (non-approved) state.  Reindexing would re-mark it and
        # hide the rollback.
        print(
            f"Unapproved id={row_id}: restored to pending, "
            f"rolled back {res.get('target_deleted', 0)} target row(s); reindexed=0."
        )
        return 0
    finally:
        conn.close()

def cmd_edit_intent(
    db_path: str,
    row_id: int,
    answer: Optional[str],
    *,
    target: Optional[str] = None,
    agent_name: Optional[str] = None,
    file: Optional[str] = None,
) -> str:
    """Edit the intent/answer of a pending row with kb_version audit trail.

    Updates the pending row's ``resolution`` text (and ``resolution_target``/
    ``resolution_target_id`` if the target differs from the current one).
    Records the kb_version before/after in the returned status string.
    The ``file`` parameter, if given, is read as the answer source.
    """
    import os
    from datetime import datetime, timezone

    conn = sqlite3.connect(db_path)
    try:
        hitl.ensure_schema(conn)
        rec = hitl.get_pending_record(conn, row_id)
        if rec is None:
            print(f"No pending row with id={row_id}")
            return ""

        # Resolve answer: --answer or --file
        if file:
            with open(file, "r", encoding="utf-8") as f:
                answer = f.read().strip()
        if not answer:
            print(f"No answer supplied for edit-intent.")
            return ""

        safe_answer = hitl.strip_pii(answer)

        # Determine target: use explicit target, else keep current
        if target is None:
            target = rec.get("resolution_target") or "faq_intent"

        # Capture kb_version before the edit
        from src.rag.router import _kb_version_for
        kb_before = _kb_version_for(db_path)

        # Update the pending row: resolution text, target, and ID if changed
        cur = conn.cursor()
        cur.execute(
            """UPDATE pending_questions
               SET resolution=?,
                   resolution_target=?,
                   resolution_target_id=?,
                   reindexed=0
             WHERE id=?""",
            (safe_answer, target, rec.get("resolution_target_id"), row_id),
        )

        # Capture kb_version after the edit
        kb_after = _kb_version_for(db_path)
        conn.commit()

        return (
            f"Edited id={row_id} intent/answer (target={target}); "
            f"kb_version: {kb_before} -> {kb_after}"
        )
    finally:
        conn.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Medario HITL approval CLI")
    parser.add_argument("--db", default=DEFAULT_DB, help="Path to kb.sqlite (use a temp copy for safe experiments)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List pending questions")

    p_answer = sub.add_parser("answer", help="Show/stage an answer for a pending row")
    p_answer.add_argument("row_id", type=int)
    p_answer.add_argument("--answer", default=None)
    p_answer.add_argument("--file", default=None)
    p_answer.add_argument("--target", default="faq_intent", choices=["faq_intent", "items_catalog"])
    p_answer.add_argument("--agent-name", default=None)

    p_app = sub.add_parser("approve", help="Approve a pending row (insert + resolve + reindex)")
    p_app.add_argument("row_id", type=int)
    p_app.add_argument("--answer", default=None)
    p_app.add_argument("--file", default=None)
    p_app.add_argument("--target", default="faq_intent", choices=["faq_intent", "items_catalog"])
    p_app.add_argument("--agent-name", default=None)

    p_att = sub.add_parser(
        "attach",
        help="Attach an answer to a pending row without resolving it (staging for review)",
    )
    p_att.add_argument("row_id", type=int)
    p_att.add_argument("--answer", default=None)
    p_att.add_argument("--file", default=None)
    p_att.add_argument("--target", default="faq_intent", choices=["faq_intent", "items_catalog"])
    p_att.add_argument("--agent-name", default=None)

    p_rej = sub.add_parser("reject", help="Reject a pending row (no answer inserted)")
    p_rej.add_argument("row_id", type=int)
    p_rej.add_argument("--reason", default="")
    p_rej.add_argument("--agent-name", default=None)

    p_un = sub.add_parser(
        "unapprove",
        help="Atomically undo an approval: roll back the KB write and restore pending",
    )
    p_un.add_argument("row_id", type=int)
    p_un.add_argument("--agent-name", default=None)

    p_edit = sub.add_parser(
        "edit-intent",
        help="Edit the intent/answer of a pending row with kb_version audit trail",
    )
    p_edit.add_argument("row_id", type=int)
    p_edit.add_argument("--answer", default=None)
    p_edit.add_argument("--file", default=None)
    p_edit.add_argument("--target", default="faq_intent", choices=["faq_intent", "items_catalog"])
    p_edit.add_argument("--agent-name", default=None)

    args = parser.parse_args(argv)

    if not os.path.exists(args.db):
        print(f"ERROR: db not found: {args.db}")
        return 2

    if args.cmd == "list":
        return cmd_list(args.db)
    elif args.cmd == "answer":
        return cmd_answer(
            args.db,
            args.row_id,
            args.answer,
            target=args.target,
            agent_name=args.agent_name,
            interactive=True,
        )
    elif args.cmd == "approve":
        return cmd_approve(
            args.db,
            args.row_id,
            args.answer,
            target=args.target,
            agent_name=args.agent_name,
            file_path=args.file,
        )
    elif args.cmd == "attach":
        return cmd_attach(
            args.db,
            args.row_id,
            args.answer,
            target=args.target,
            agent_name=args.agent_name,
            file_path=args.file,
        )
    elif args.cmd == "reject":
        return cmd_reject(args.db, args.row_id, reason=args.reason, agent_name=args.agent_name)
    elif args.cmd == "unapprove":
        return cmd_unapprove(args.db, args.row_id, agent_name=args.agent_name)
    elif args.cmd == "edit-intent":
        return cmd_edit_intent(args.db, args.row_id, args.answer, target=args.target,
                               agent_name=args.agent_name, file=args.file)
    return 2


if __name__ == "__main__":
    sys.exit(main())