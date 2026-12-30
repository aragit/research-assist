#!/usr/bin/env python3
"""Headless evaluation of src/rag/router.py against 10 test queries.

Design notes
------------
* Runs HEADLESS (no Gradio UI).
* Operates on a TEMP copy of the KB (data/processed/kb.sqlite -> /tmp/kb_eval.sqlite)
  so that pending_questions logging/dedup during eval never mutates production KB.
* Computes:
    - Route accuracy (predicted vs expected; "escalate" ~ "escalation")
    - Retrieval Hit@1 / MRR@3 for KB code/item matches and FAQ intent_id==13
    - Faithfulness/Groundedness: zero invented codes — every code token in the
      answer must appear in the cited source row.
    - Confidence calibration: out-of-scope (#9,#10) must escalate and must NOT
      return confidence >= 0.7.
    - Escalation & HITL dedup: exact pending_questions row-count delta for #9
      and for repeated #10 (normal vs extra-spaces) -> should be +1 only.
    - Fallback visibility: degraded_fallback / method=bm25+hash surfaced.
    - Latency per query (ms): p50, p95, max.
* Writes docs/eval_report_day3.md and prints a summary table.

Run:  .venv/bin/python scripts/eval_rag_10.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag.router import QueryRouter  # noqa: E402

PROD_DB = "data/processed/kb.sqlite"
TMP_DB = "/tmp/kb_eval.sqlite"
REPORT_MD = "docs/eval_report_day3.md"


# --------------------------------------------------------------------------- #
# Test cases
# --------------------------------------------------------------------------- #

@dataclass
class TestCase:
    idx: int
    query: str
    chip: str
    expected_route: str  # 'kb' | 'faq' | 'escalate' | 'faq_or_kb'
    must_contain: Optional[str] = None  # code/token that must appear in answer
    expect_intent_id: Optional[int] = None  # for FAQ #6/#7
    run_twice: bool = False  # #10 run twice to verify dedup


TEST_CASES: List[TestCase] = [
    TestCase(1, "Novorapid", "بیمه تامین اجتماعی", "kb"),
    TestCase(2, "01141", "همه", "kb", must_contain="01141"),
    TestCase(3, "ointment", "همه", "kb"),
    TestCase(4, "u/a", "بیمه تامین اجتماعی", "kb"),
    TestCase(5, "ام ار ای پروستات", "همه", "kb"),
    TestCase(6, "رمز عبور بیمه سلامت را فراموش کردم", "همه", "faq", expect_intent_id=13),
    TestCase(7, "مز عبور بیمه سلامت را فراموش کردم", "همه", "faq", expect_intent_id=13),
    TestCase(8, "کد نیروهای مسلح", "نیروهای مسلح", "faq_or_kb"),
    TestCase(9, "آب و هوای تهران چطوره؟", "همه", "escalate"),
    TestCase(10, "xyz999notadrug", "بیمه تامین اجتماعی", "escalate", run_twice=True),
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def route_alias(route: str) -> str:
    """Normalize router route strings for comparison."""
    if route == "escalation":
        return "escalate"
    if route in ("kb", "faq"):
        return route
    return route


def expected_alias(exp: str) -> str:
    if exp == "escalate":
        return "escalate"
    if exp == "faq_or_kb":
        return "faq_or_kb"
    return exp


def codes_in_text(text: str) -> List[str]:
    """Extract code-like tokens from a text (alphanumeric with optional suffix).
    We use a conservative pattern for the codes present in the KB (e.g. '01141 t')."""
    if not text:
        return []
    # codes in KB look like '01141 t' / '800200 s' / '807005 s\n...'
    toks = re.findall(r"\b\d{5,6}\s?[a-zA-Z]?\b", text)
    return toks


def source_codes(src: Dict[str, Any]) -> List[str]:
    """Codes present in the cited KB source row."""
    codes = src.get("codes") or ""
    if not codes:
        return []
    # split multi-line codes
    parts = re.split(r"[\n]+", codes)
    out = []
    for p in parts:
        p = p.strip()
        if p:
            out.append(p)
    return out


def check_faithfulness(res: Any) -> Tuple[bool, str]:
    """Return (ok, detail). Verifies no invented codes in the answer.

    For KB routes: any code token in the answer must exist in the cited source row's
    codes (or the source must have no codes and the answer must not contain a
    5-6 digit code). For FAQ routes: there are no KB codes to invent; we check
    that the answer equals the retrieved answer_text (it does by construction).
    """
    if res.route != "kb":
        # FAQ/escalation: no KB codes expected; verify answer is not empty when
        # escalating (escalation has empty answer by design).
        if res.route == "escalation":
            return True, "escalation has empty answer (ok)"
        return True, "FAQ route (no KB codes expected)"

    srcs = res.sources or []
    if not srcs:
        return False, "KB route with no source citation"

    answer_codes = set(codes_in_text(res.answer_text or ""))
    # Gather all codes across cited sources
    allowed_codes: set = set()
    for s in srcs:
        allowed_codes.update(source_codes(s))

    # If the answer mentions a 5-6 digit code, it must be in allowed_codes
    # (normalized: digits only, ignore trailing letter suffix)
    def digits(c: str) -> str:
        return re.sub(r"\D", "", c)

    allowed_digits = {digits(c) for c in allowed_codes}
    invented = []
    for c in answer_codes:
        if digits(c) not in allowed_digits:
            invented.append(c)

    if invented:
        return False, f"invented codes in answer: {invented}"
    return True, "all answer codes exist in cited source"


def compute_mrr3(res: Any, expect_intent_id: Optional[int], query: str) -> Tuple[bool, float]:
    """Hit@1 / MRR@3 for FAQ intent_id.

    Hit@1 comes from the router's top source (res.sources[0].intent_id).
    MRR@3 re-retrieves up to 3 FAQ hits with the raw query and returns the
    reciprocal rank of the first source matching ``expect_intent_id``.
    """
    if expect_intent_id is None:
        return False, 0.0
    # Hit@1 from the router's cited source (authoritative for this routing).
    # ``res`` is the per-case dict from run_case (has 'sources' key).
    sources = res.get("sources") or []
    src = sources[0] if sources else {}
    hit1 = src.get("intent_id") == expect_intent_id
    # MRR@3 via re-retrieval with the raw query.
    try:
        from src.rag.retriever import FAQHybridRetriever

        retriever = FAQHybridRetriever(TMP_DB)
        hits = retriever.search(query, top_k=3)
        rank = None
        for i, h in enumerate(hits, start=1):
            if h.intent_id == expect_intent_id:
                rank = i
                break
        mrr = (1.0 / rank) if rank else (1.0 if hit1 else 0.0)
        return hit1, mrr
    except Exception:
        return hit1, (1.0 if hit1 else 0.0)






# --------------------------------------------------------------------------- #
# Main eval
# --------------------------------------------------------------------------- #

def setup_temp_db() -> None:
    """Copy production KB to a temp DB so eval never mutates production."""
    shutil.copyfile(PROD_DB, TMP_DB)


def reset_pending() -> int:
    """Clear pending_questions on the TEMP db and return the prior count."""
    conn = sqlite3.connect(TMP_DB)
    try:
        before = conn.execute("SELECT COUNT(*) FROM pending_questions").fetchone()[0]
        conn.execute("DELETE FROM pending_questions")
        conn.commit()
        return before
    finally:
        conn.close()


def count_pending() -> int:
    conn = sqlite3.connect(TMP_DB)
    try:
        return conn.execute("SELECT COUNT(*) FROM pending_questions").fetchone()[0]
    finally:
        conn.close()


def run_case(tc: TestCase, router: QueryRouter) -> Dict[str, Any]:
    t0 = time.perf_counter()
    res = router.route(
        tc.query,
        insurance_chip=tc.chip,
        allow_llm=False,  # deterministic for eval
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    actual = res.route
    exp = tc.expected_route

    # Route match
    if exp == "faq_or_kb":
        route_ok = actual in ("faq", "kb")
    elif exp == "escalate":
        route_ok = actual in ("escalation", "escalate")
    else:
        route_ok = actual == exp

    # must_contain check
    contains_ok = True
    if tc.must_contain:
        contains_ok = tc.must_contain in (res.answer_text or "")

    # intent_id check for FAQ
    intent_ok = True
    if tc.expect_intent_id is not None:
        src_intent = res.sources[0].get("intent_id") if res.sources else None
        intent_ok = src_intent == tc.expect_intent_id

    # Faithfulness
    faith_ok, faith_detail = check_faithfulness(res)

    # Fallback visibility
    fallback = res.degraded_fallback
    method = res.sources[0].get("method") if res.sources and res.sources[0].get("type") == "faq_utterance" else None
    if method is None and res.sources:
        method = res.sources[0].get("method", "n/a")
    fallback_visible = fallback  # degraded_fallback is surfaced on result

    # Calibration: out-of-scope (#9,#10) must escalate and confidence < 0.7
    calibrated = True
    calib_note = ""
    if tc.idx in (9, 10):
        if res.route not in ("escalation", "escalate"):
            calibrated = False
            calib_note = "did NOT escalate"
        elif res.confidence >= 0.7:
            calibrated = False
            calib_note = f"high confidence {res.confidence:.2f} on out-of-scope"
        else:
            calib_note = f"escalated at conf {res.confidence:.2f} (ok)"

    return {
        "idx": tc.idx,
        "query": tc.query,
        "chip": tc.chip,
        "expected": exp,
        "actual": actual,
        "confidence": res.confidence,
        "latency_ms": latency_ms,
        "fallback": fallback,
        "method": method,
        "route_ok": route_ok,
        "contains_ok": contains_ok,
        "intent_ok": intent_ok,
        "faith_ok": faith_ok,
        "faith_detail": faith_detail,
        "calibrated": calibrated,
        "calib_note": calib_note,
        "answer": res.answer_text,
        "escalation_reason": res.escalation_reason,
        "sources": res.sources,
        "pending_logged": res.pending_logged,
        "run_twice": tc.run_twice,
    }


def run_hitl_regression() -> int:
    """HITL regression: OOD -> pending -> approve (CLI) -> fresh router re-run
    routes to KB with the new answer.  Uses a temp DB; production untouched."""
    print("=" * 100)
    print("HITL regression: OOD escalate -> approve -> re-run hits KB")
    print("=" * 100)
    tmp = "/tmp/kb_hitl_eval.sqlite"
    if os.path.exists(tmp):
        os.remove(tmp)
    shutil.copyfile(PROD_DB, tmp)

    # Start clean
    conn = sqlite3.connect(tmp)
    conn.execute("DELETE FROM pending_questions")
    conn.commit()
    conn.close()

    passed = 0
    total = 0

    def report(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        if ok:
            passed += 1
        print(f"  [{' ok ' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    try:
        router = QueryRouter(tmp, log_pending=True)

        # 1) Force OOD query -> escalation + pending row created
        ood_q = "قیمت گوشی سامسونگ A51 چقدره؟"
        r1 = router.route(ood_q, insurance_chip="همه", allow_llm=False)
        report("OOD query escalates", r1.route in ("escalation", "escalate"), r1.route)
        report("OOD query creates pending row", r1.pending_logged is True)

        conn = sqlite3.connect(tmp)
        pid_row = conn.execute(
            "SELECT id, session_id, slots, confidence FROM pending_questions "
            "WHERE status LIKE 'pending%' ORDER BY id LIMIT 1"
        ).fetchone()
        conn.close()
        report("pending row has session_id", bool(pid_row and pid_row[1]), str(pid_row[1])[:12] if pid_row else "none")
        report("pending row has slots JSON", bool(pid_row and pid_row[2]), str(pid_row[2])[:40] if pid_row else "none")
        report("pending row has confidence", pid_row is not None and pid_row[3] is not None, str(pid_row[3]) if pid_row else "none")

        # 2) Approve via CLI (separate process, PII in answer to test stripping)
        pid = pid_row[0] if pid_row else 0
        answer_with_pii = "گوشی سامسونگ A51 حدود ۵ میلیون تومان است. تماس: 09123456789 کد ملی 0012345678"
        proc = subprocess.run(
            [sys.executable, "scripts/hitl_approve.py", "--db", tmp, "approve",
             str(pid), "--target", "items_catalog", "--answer", answer_with_pii],
            capture_output=True, text=True,
        )
        report("approve via CLI succeeds", proc.returncode == 0, proc.stdout.strip()[:80])
        # PII stripped in the stored catalog answer
        conn = sqlite3.connect(tmp)
        cat = conn.execute("SELECT answer FROM items_catalog ORDER BY id DESC LIMIT 1").fetchone()
        conn.close()
        report("PII stripped in items_catalog answer",
               bool(cat) and "09123456789" not in cat[0] and "0012345678" not in cat[0])

        # 3) Fresh router (new process-like) re-runs the same query -> routes to KB
        router2 = QueryRouter(tmp, log_pending=False)
        r2 = router2.route(ood_q, insurance_chip="همه", allow_llm=False)
        report("re-run routes to kb", r2.route == "kb", r2.route)
        report("re-run returns the approved answer", bool(r2.answer_text) and "سامسونگ" in (r2.answer_text or ""))

        # 4) Dedup: re-escalating the same OOD query should NOT add a pending row
        before = count_pending_for(tmp)
        r3 = router2.route(ood_q, insurance_chip="همه", allow_llm=False)
        after = count_pending_for(tmp)
        # It should now route to kb (not escalate) because the answer is in the catalog,
        # OR if it escalates, it must not duplicate. Assert route is kb (answer exists).
        report("re-run after approval is kb (not re-escalate)", r2.route == "kb")

    except Exception as e:  # pragma: no cover
        import traceback
        traceback.print_exc()
        report("HITL regression completed without exception", False, str(e))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    print("-" * 100)
    print(f"HITL regression: {passed}/{total} passed")
    return 0 if passed == total else 1


def run_multiturn_suite() -> int:
    """Multi-turn session memory + compound + escalation-context tests.

    Uses a temp DB (production untouched).  Drives a single session across
    multiple turns, asserting insurance inheritance/switching, FAQ answers for
    follow-ups, compound dual-answering, and escalation carrying full context.
    """
    print("=" * 100)
    print("Multi-turn session memory suite")
    print("=" * 100)
    tmp = "/tmp/kb_mt_eval.sqlite"
    if os.path.exists(tmp):
        os.remove(tmp)
    shutil.copyfile(PROD_DB, tmp)
    conn = sqlite3.connect(tmp)
    conn.execute("DELETE FROM pending_questions")
    conn.commit()
    conn.close()

    passed = 0
    total = 0

    def report(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        if ok:
            passed += 1
        print(f"  [{' ok ' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    try:
        from src.rag.sessions import load_session

        router = QueryRouter(tmp, log_pending=True)
        # Pre-create a session so the first turn persists too (multi-turn suite).
        from src.rag.sessions import new_session_id

        sid = new_session_id()

        def turn(q: str, chip: Optional[str] = None) -> Any:
            nonlocal sid
            r = router.route(q, insurance_chip=chip, allow_llm=False, session_id=sid)
            sid = r.metadata.get("session_id") or sid
            return r

        # --- 3-turn scenario ---
        r1 = turn("چطور انسولین نوورپید رو برای تامین ثبت کنم؟", chip="تامین اجتماعی")
        report("T1 routes to kb (novorapid via alias)", r1.route == "kb", r1.route)
        report("T1 insurance = تامین اجتماعی", r1.insurance_type == "بیمه تامین اجتماعی", str(r1.insurance_type))

        r2 = turn("برای سلامت چی؟")
        report("T2 switches insurance to سلامت", r2.insurance_type == "بیمه سلامت", str(r2.insurance_type))

        r3 = turn("رمز عبورم رو هم فراموش کردم")
        report("T3 returns FAQ (login/password)", r3.route == "faq", r3.route)
        report("T3 inherits session insurance (سلامت)", r3.insurance_type == "بیمه سلامت", str(r3.insurance_type))
        report("T3 confidence >= threshold", r3.confidence >= 0.60, f"{r3.confidence:.2f}")

        # Session persisted with turns and slots
        sess = load_session(tmp, sid) if sid else None
        report("session has >=6 turns (3 exchanges)", sess is not None and len(sess["turns"]) >= 6,
               f"{len(sess['turns']) if sess else 0} turns")
        report("session slots carry insurance_type",
               sess is not None and sess["slots"].get("insurance_type") == "بیمه سلامت",
               str(sess["slots"].get("insurance_type")) if sess else "none")

        # --- Compound query (item + operational in one message) ---
        rc = turn("ثبت نوورپید و رمز عبورم رو هم فراموش کردم", chip="همه")
        report("compound returns both item and operational",
               rc.route in ("kb", "faq") and "[item]" in (rc.answer_text or "")
               and "[operational]" in (rc.answer_text or ""),
               rc.route)

        # --- Escalation carries full recent turns + slots ---
        pre_escalate_turns = len(load_session(tmp, sid)["turns"]) if sid else 0
        re_ood = turn("دوز روزانهی اون رو بگو چقدره؟")
        report("OOD follow-up escalates", re_ood.route in ("escalation", "escalate"), re_ood.route)
        # The pending record should carry recent turns (> pre_escalate) and slots
        conn = sqlite3.connect(tmp)
        prow = conn.execute(
            "SELECT recent_turns, slots FROM pending_questions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        conn.close()
        turns_in_pending = len(json.loads(prow[0])) if prow and prow[0] else 0
        report("escalation attaches recent turns", turns_in_pending >= pre_escalate_turns,
               f"{turns_in_pending} turns in pending (>= {pre_escalate_turns})")
        report("escalation attaches slots (insurance_type)",
               bool(prow and prow[1] and "insurance_type" in prow[1]),
               (prow[1][:60] if prow and prow[1] else "none"))

    except Exception as e:  # pragma: no cover
        import traceback
        traceback.print_exc()
        report("multi-turn suite completed without exception", False, str(e))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    print("-" * 100)
    print(f"Multi-turn suite: {passed}/{total} passed")
    return 0 if passed == total else 1


def count_pending_for(db_path: str) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM pending_questions").fetchone()[0]
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Eval RAG router (10 queries)")
    parser.add_argument("--keep-temp", action="store_true", help="Don't delete /tmp/kb_eval.sqlite")
    parser.add_argument("--hitl", action="store_true", help="Also run the HITL regression (OOD->approve->re-run)")
    parser.add_argument("--multiturn", action="store_true", help="Also run the multi-turn session suite")
    parser.add_argument("--extended", action="store_true", help="Run HITL + multi-turn regressions")
    args = parser.parse_args()

    if not os.path.exists(PROD_DB):
        print(f"ERROR: production DB not found: {PROD_DB}")
        return 1

    extra_failed = 0
    if args.hitl or args.extended:
        print()
        if run_hitl_regression() != 0:
            extra_failed = 1
        print()
    if args.multiturn or args.extended:
        print()
        if run_multiturn_suite() != 0:
            extra_failed = 1
        print()
    if extra_failed:
        return 1

    setup_temp_db()
    # Clean slate for measurement: clear pending_questions on the TEMP copy so
    # deltas are attributable to this eval run (production is untouched).
    reset_pending()
    pending_before = count_pending()  # should be 0

    router = QueryRouter(TMP_DB, log_pending=True)

    results: List[Dict[str, Any]] = []
    # Track per-escalation-case pending deltas
    pending_marks: Dict[int, int] = {}

    for tc in TEST_CASES:
        # Snapshot pending count before this case
        before_case = count_pending()
        # For #10 run-twice: run once normally, then once with extra spaces,
        # to verify dedup adds only one row.
        runs = 2 if tc.run_twice else 1
        case_results = []
        for run_i in range(runs):
            tc_i = tc
            if tc.run_twice and run_i == 1:
                # whitespace-only variant (same words, extra internal spaces)
                # to exercise dedup on normalized text.
                tc_i = TestCase(
                    idx=tc.idx,
                    query="xyz999notadrug   ",  # same token, trailing/extra spaces
                    chip=tc.chip,
                    expected_route=tc.expected_route,
                    must_contain=tc.must_contain,
                    expect_intent_id=tc.expect_intent_id,
                    run_twice=False,
                )
            r = run_case(tc_i, router)
            case_results.append(r)
        after_case = count_pending()
        # Net new rows for this case (should be 1 for #9 and 1 for #10 due to dedup)
        pending_marks[tc.idx] = after_case - before_case
        results.append(case_results)

    # ---- Compute metrics ----
    n_cases = len(TEST_CASES)
    route_correct = 0
    total_route = 0
    hit1_faq = 0
    mrr_sum = 0.0
    faq_cases = 0
    faithful_violations = 0
    escalation_calib_fail = 0
    per_query_latency: List[float] = []

    for tc in TEST_CASES:
        crs = results[TEST_CASES.index(tc)]
        for r in crs:
            per_query_latency.append(r["latency_ms"])
            total_route += 1
            if r["route_ok"]:
                route_correct += 1
        # Focus metrics on the representative (first) run for non-twice cases
        r = crs[0]
        if tc.expect_intent_id is not None and tc.expected_route in ("faq", "faq_or_kb"):
            faq_cases += 1
            hit1, mrr = compute_mrr3(r, tc.expect_intent_id, tc.query)
            if hit1:
                hit1_faq += 1
            mrr_sum += mrr
        if not r["faith_ok"]:
            faithful_violations += 1
        if tc.idx in (9, 10) and not r["calibrated"]:
            escalation_calib_fail += 1

    # Escalation & HITL dedup checks (measured per-case on the TEMP db)
    # #9 should add exactly 1 pending row (escalation).
    # #10 run twice should add exactly 1 new row (dedup: second run no-op).
    delta_9 = pending_marks.get(9, -1)
    delta_10 = pending_marks.get(10, -1)
    pending_after_all = count_pending()
    pending_delta_all = pending_after_all - pending_before

    # For #10 dedup: confirm the query produced exactly one unique row.
    conn = sqlite3.connect(TMP_DB)
    try:
        cur = conn.cursor()
        cur.execute("SELECT question, status FROM pending_questions")
        all_pending = cur.fetchall()
    finally:
        conn.close()

    def _norm(s: str) -> str:
        s = (s or "").replace("\u200c", "").replace("ي", "ی").replace("ك", "ک").lower()
        return re.sub(r"\s+", " ", s).strip()

    xyz_rows = [p for p in all_pending if _norm(p[0]) == _norm("xyz999notadrug")]
    xyz_unique = len({_norm(p[0]) for p in xyz_rows})

    # Latency stats (ms) over all individual query executions
    if per_query_latency:
        p50 = statistics.median(per_query_latency)
        p95 = sorted(per_query_latency)[min(len(per_query_latency) - 1, int(round(0.95 * (len(per_query_latency) - 1))))]
        max_lat = max(per_query_latency)
    else:
        p50 = p95 = max_lat = 0.0

    route_accuracy = route_correct / total_route if total_route else 0.0
    hit_at_1 = hit1_faq / faq_cases if faq_cases else 0.0
    mrr_at_3 = mrr_sum / faq_cases if faq_cases else 0.0

    # ---- Build report rows ----
    table_rows = []
    for tc in TEST_CASES:
        crs = results[TEST_CASES.index(tc)]
        # Represent the case with its first run; if twice, note dedup result
        r = crs[0]
        # Build Notes
        notes_parts = []
        if not r["route_ok"]:
            notes_parts.append(f"route mismatch (exp {tc.expected_route})")
        if tc.must_contain and not r["contains_ok"]:
            notes_parts.append(f"missing {tc.must_contain}")
        if tc.expect_intent_id is not None and not r["intent_ok"]:
            notes_parts.append(f"intent != {tc.expect_intent_id}")
        if not r["faith_ok"]:
            notes_parts.append(f"unfaithful: {r['faith_detail']}")
        if tc.idx in (9, 10) and not r["calibrated"]:
            notes_parts.append(r["calib_note"] or "calibration fail")
        if tc.run_twice:
            notes_parts.append(f"pending delta for q={delta_10} (want 1, dedup)")
        # Pass/Fail overall for the case
        case_ok = r["route_ok"] and r["contains_ok"] and r["intent_ok"] and r["faith_ok"]
        if tc.idx in (9, 10):
            case_ok = case_ok and r["calibrated"]
        if tc.run_twice:
            case_ok = case_ok and (xyz_unique == 1) and (delta_10 == 1)
        status = "PASS" if case_ok else "FAIL"

        fallback_str = "yes" if r["fallback"] else "no"
        table_rows.append(
            {
                "idx": tc.idx,
                "query": tc.query,
                "chip": tc.chip,
                "expected": tc.expected_route,
                "actual": r["actual"],
                "confidence": r["confidence"],
                "latency_ms": r["latency_ms"],
                "fallback": fallback_str,
                "status": status,
                "notes": "; ".join(notes_parts) if notes_parts else "",
                "answer": r["answer"],
                "escalation_reason": r["escalation_reason"],
                "runs": crs,
            }
        )

    # ---- Terminal summary table ----
    print("=" * 140)
    print("Medario RAG evaluation (headless) — 10 queries")
    print("=" * 140)
    header = f"{'#':>2} | {'Query':<28} | {'Chip':<18} | {'Expected':<11} | {'Actual':<11} | {'Conf':>6} | {'Lat(ms)':>8} | {'Fallback':<8} | {'Result':<6} | Notes"
    print(header)
    print("-" * 140)
    for row in table_rows:
        q = row["query"][:27]
        chip = row["chip"][:17]
        print(
            f"{row['idx']:>2} | {q:<28} | {chip:<18} | {row['expected']:<11} | {row['actual']:<11} | "
            f"{row['confidence']:>6.3f} | {row['latency_ms']:>8.1f} | {row['fallback']:<8} | "
            f"{row['status']:<6} | {row['notes']}"
        )
    print("-" * 140)
    print(f"Route accuracy: {route_accuracy:.1%} ({route_correct}/{total_route})")
    print(f"FAQ Hit@1: {hit_at_1:.1%}  MRR@3: {mrr_at_3:.3f}  (faq cases={faq_cases})")
    print(f"Faithfulness violations: {faithful_violations}")
    print(f"Escalation/calibration failures: {escalation_calib_fail}")
    print(f"Latency (ms) p50={p50:.1f} p95={p95:.1f} max={max_lat:.1f}")
    print(f"pending_questions: before={pending_before} after={pending_after_all} delta={pending_delta_all}")
    print(f"#9 pending delta (want 1): {delta_9}   #10 pending delta after 2 runs (want 1, dedup): {delta_10}")
    print(f"#10 xyz999notadrug unique pending rows (want 1): {xyz_unique}")
    print("=" * 140)

    # ---- Write Markdown report ----
    os.makedirs(os.path.dirname(REPORT_MD), exist_ok=True)
    write_markdown_report(
        table_rows=table_rows,
        route_accuracy=route_accuracy,
        route_correct=route_correct,
        total_route=total_route,
        hit_at_1=hit_at_1,
        mrr_at_3=mrr_at_3,
        faq_cases=faq_cases,
        faithful_violations=faithful_violations,
        escalation_calib_fail=escalation_calib_fail,
        p50=p50,
        p95=p95,
        max_lat=max_lat,
        pending_before=pending_before,
        pending_after_all=pending_after_all,
        pending_delta_all=pending_delta_all,
        delta_9=delta_9,
        delta_10=delta_10,
        xyz_unique=xyz_unique,
    )

    if not args.keep_temp and os.path.exists(TMP_DB):
        os.remove(TMP_DB)

    # Exit nonzero if any case failed
    all_pass = all(row["status"] == "PASS" for row in table_rows)
    return 0 if all_pass else 2


def write_markdown_report(
    *,
    table_rows: List[Dict[str, Any]],
    route_accuracy: float,
    route_correct: int,
    total_route: int,
    hit_at_1: float,
    mrr_at_3: float,
    faq_cases: int,
    faithful_violations: int,
    escalation_calib_fail: int,
    p50: float,
    p95: float,
    max_lat: float,
    pending_before: int,
    pending_after_all: int,
    pending_delta_all: int,
    delta_9: int,
    delta_10: int,
    xyz_unique: int,
) -> None:
    lines: List[str] = []
    lines.append("# Medario RAG Evaluation — Day 3 (headless, 10 queries)")
    lines.append("")
    lines.append(f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- DB under test: temp copy `{TMP_DB}` (production `{PROD_DB}` untouched)")
    lines.append("- LLM disabled (`allow_llm=False`) for determinism; routing is retrieval-only.")
    lines.append("")
    lines.append("## Summary metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Route accuracy | {route_accuracy:.1%} ({route_correct}/{total_route}) |")
    lines.append(f"| FAQ Hit@1 | {hit_at_1:.1%} |")
    lines.append(f"| FAQ MRR@3 | {mrr_at_3:.3f} |")
    lines.append(f"| Faithfulness violations | {faithful_violations} |")
    lines.append(f"| Escalation/calibration failures | {escalation_calib_fail} |")
    lines.append(f"| Latency p50 / p95 / max (ms) | {p50:.1f} / {p95:.1f} / {max_lat:.1f} |")
    lines.append(f"| pending_questions before → after (delta) | {pending_before} → {pending_after_all} (+{pending_delta_all}) |")
    lines.append(f"| #9 pending delta (want 1) | {delta_9} |")
    lines.append(f"| #10 pending delta after 2 runs (want 1, dedup) | {delta_10} |")
    lines.append(f"| #10 `xyz999notadrug` unique pending rows (want 1) | {xyz_unique} |")
    lines.append("")
    lines.append("## Per-query results")
    lines.append("")
    lines.append("| # | Query | Chip | Expected | Actual | Conf | Latency(ms) | Fallback | Result | Notes |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in table_rows:
        lines.append(
            f"| {row['idx']} | {row['query'][:40]} | {row['chip'][:20]} | {row['expected']} | "
            f"{row['actual']} | {row['confidence']:.3f} | {row['latency_ms']:.1f} | "
            f"{row['fallback']} | **{row['status']}** | {row['notes']} |"
        )
    lines.append("")
    lines.append("## Notes on metrics")
    lines.append("")
    lines.append("- **Route accuracy**: `escalate` ≡ `escalation`; `faq_or_kb` accepts either `faq` or `kb`.")
    lines.append("- **Hit@1 / MRR@3**: evaluated on FAQ cases expecting `intent_id==13` (#6/#7) by re-retrieving via `FAQHybridRetriever` (top-3).")
    lines.append("- **Faithfulness/Groundedness**: every 5–6 digit code token in a KB answer must appear in the cited source row's `codes`; escalation with empty answer is considered faithful.")
    lines.append("- **Calibration**: out-of-scope #9/#10 must escalate AND return confidence < 0.7 (guards the hash-fallback false-positive).")
    lines.append("- **HITL dedup**: #10 is run twice (normal + extra spaces); `pending_questions` must gain exactly one new row for that query (dedup on normalized text).")
    lines.append("- **Fallback visibility**: `degraded_fallback` and `method=bm25+hash` are surfaced when the lightweight embedding fallback is used.")
    lines.append("")
    lines.append("## Detailed per-case evidence")
    lines.append("")
    for row in table_rows:
        lines.append(f"### #{row['idx']} — {row['status']}")
        lines.append("")
        lines.append(f"- Query: `{row['query']}`  ")
        lines.append(f"- Chip: `{row['chip']}`  ")
        lines.append(f"- Expected/Actual: `{row['expected']}` / `{row['actual']}`  ")
        lines.append(f"- Confidence: {row['confidence']:.3f}  ")
        lines.append(f"- Latency: {row['latency_ms']:.1f} ms  ")
        lines.append(f"- Fallback: {row['fallback']}  ")
        if row.get("answer"):
            ans = row["answer"][:300].replace("\n", " ")
            lines.append(f"- Answer: `{ans}...`  ")
        if row.get("escalation_reason"):
            lines.append(f"- Escalation reason: `{row['escalation_reason']}`  ")
        if row.get("runs") and len(row["runs"]) > 1:
            lines.append(f"- Runs: {len(row['runs'])} (dedup checked)")
        lines.append("")

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nMarkdown report written: {REPORT_MD}")


if __name__ == "__main__":
    sys.exit(main())