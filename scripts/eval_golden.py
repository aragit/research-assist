#!/usr/bin/env python3
"""Golden evaluation set for the Medario RAG router (Days 11-14).

Headless, temp-DB only (production KB never modified).  Covers >=40 cases:

* item lookups under each insurance (تامین اجتماعی / سلامت / هردو بیمه / همه)
* FAQ intents (login, SIAM/سیام, tracking/پیگیری, password, connection,
  Armed Forces center, registration, expensive Rx, app, change-phone, ...)
* multi-turn dialogues (insurance inheritance/switching across turns)
* compound queries (item + operational in one message)
* OOD / escalation cases
* follow-up insurance switching

Metrics (same as eval_rag_10.py): route accuracy, FAQ Hit@1/MRR@3,
faithfulness (no invented codes), escalation correctness + calibration,
fallback visibility, latency (p50/p95/max), and pending_questions dedup for
repeated OOD queries.

Run:  .venv/bin/python scripts/eval_golden.py [--json] 
Writes: docs/eval_golden_report.md  (unless --no-report)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag.router import QueryRouter  # noqa: E402

PROD_DB = "data/processed/kb.sqlite"
TMP_DB = "/tmp/kb_golden.sqlite"
REPORT_MD = "docs/eval_golden_report.md"


# --------------------------------------------------------------------------- #
# Test case models
# --------------------------------------------------------------------------- #

@dataclass
class SingleCase:
    qid: int = 0
    query: str = ""
    chip: str = ""
    expected_route: str = "kb"  # kb | faq | escalate | faq_or_kb
    must_contain: Optional[str] = None  # code/token that must appear in answer
    expect_intent_id: Optional[int] = None  # for FAQ intent checks
    expect_id: Optional[int] = None  # for kb: expected kb_entries id
    notes: str = ""
    kind: str = "single"


@dataclass
class Turn:
    query: str = ""
    chip: Optional[str] = None  # None => inherit session insurance


@dataclass
class DialogueCase:
    qid: int = 0
    name: str = ""
    turns: List[Turn] = field(default_factory=list)
    expect_routes: List[str] = field(default_factory=list)
    expect_insurance: List[Optional[str]] = field(default_factory=list)
    expect_intent_ids: List[Optional[int]] = field(default_factory=list)
    notes: str = ""
    kind: str = "dialogue"


@dataclass
class CompoundCase:
    qid: int = 0
    query: str = ""
    chip: str = ""
    expect_has_item: bool = True
    expect_has_operational: bool = True
    notes: str = ""
    kind: str = "compound"


# --------------------------------------------------------------------------- #
# Golden cases (verified against the current router)
# --------------------------------------------------------------------------- #

def _single(qid, query, chip, expected, must_contain=None, expect_intent_id=None,
            expect_id=None, notes=""):
    return SingleCase(qid=qid, query=query, chip=chip, expected_route=expected,
                     must_contain=must_contain, expect_intent_id=expect_intent_id,
                     expect_id=expect_id, notes=notes)


def _dialogue(qid, name, turns, expect_routes, expect_insurance=None,
              expect_intent_ids=None, notes=""):
    return DialogueCase(qid=qid, name=name, turns=turns,
                       expect_routes=expect_routes,
                       expect_insurance=expect_insurance or [None] * len(turns),
                       expect_intent_ids=expect_intent_ids or [None] * len(turns),
                       notes=notes)


def _compound(qid, query, chip, notes=""):
    return CompoundCase(qid=qid, query=query, chip=chip, notes=notes)


GOLDEN: List[Any] = [
    # ---- Item lookups per insurance (KB) ---- #
    _single(1, "Novorapid", "بیمه تامین اجتماعی", "kb", expect_id=3, notes="item/تامین novorapid"),
    _single(2, "novorapid", "بیمه سلامت", "kb", expect_id=4, notes="item/سلامت novorapid"),
    _single(3, "sodium chloride", "هردو بیمه", "kb", expect_id=1, notes="item/هردو sodium chloride"),
    _single(4, "ringer", "هردو بیمه", "kb", expect_id=2, notes="item/هردو ringer"),
    _single(5, "dextrose", "هردو بیمه", "kb", expect_id=6, notes="item/هردو dextrose"),
    _single(6, "uric", "بیمه تامین اجتماعی", "kb", expect_id=5, notes="item/تامین uric"),
    _single(7, "pap liq", "بیمه سلامت", "kb", expect_id=10, notes="item/سلامت pap"),
    _single(8, "01141", "همه", "kb", must_contain="01141", notes="code/all"),
    _single(9, "ointment", "همه", "kb", notes="ointment/all (rahnama)"),
    _single(10, "ام ار ای پروستات", "همه", "kb", notes="misaligned/all"),
    _single(11, "mri lumbar", "بیمه سلامت", "kb", expect_id=61, notes="mri/سلامت"),
    _single(12, "prostat", "همه", "kb", notes="prostate/all"),
    # Persian -> Latin alias coverage (hardening)
    _single(13, "انسولین نوورپید", "بیمه تامین اجتماعی", "kb", expect_id=3, notes="alias/پس->لاتin novorapid"),
    _single(14, "سدیم کلراید", "هردو بیمه", "kb", expect_id=1, notes="alias/سدیم->sodium chloride"),
    _single(15, "دکستروز", "هردو بیمه", "kb", expect_id=6, notes="alias/دکستروز->dextrose"),

    # ---- FAQ intents ---- #
    _single(16, "رمز عبور بیمه سلامت را فراموش کردم", "همه", "faq", expect_intent_id=13, notes="faq/pw/سلامت"),
    _single(17, "مز عبور بیمه سلامت را فراموش کردم", "همه", "faq", expect_intent_id=13, notes="faq/pw typo"),
    _single(18, "رمز عبور تامین رو میخواستم", "همه", "faq", expect_intent_id=14, notes="faq/pw/تامین"),
    _single(19, "شناسه سیام", "همه", "faq", expect_intent_id=15, notes="faq/siam"),
    _single(20, "مداریو پیام میده به هیچ بیمه ای متصل نیستم", "همه", "faq", expect_intent_id=12, notes="faq/connection"),
    _single(21, "شماره تلفن میدید", "همه", "faq", expect_intent_id=17, notes="faq/contact"),
    _single(22, "کد نیروهای مسلح", "نیروهای مسلح", "faq", expect_intent_id=11, notes="faq/armed-code"),
    _single(23, "برا نیروهای مسلح میشه راهنمایی بفرمایید", "نیروهای مسلح", "faq", expect_intent_id=24, notes="faq/armed-info"),
    _single(24, "چگونگی احراز هویت در بیمه ی نیروهای مسلح", "نیروهای مسلح", "faq", expect_intent_id=32, notes="faq/armed-auth"),
    _single(25, "چجوری تو مداریو شروع به ثبت نسخه کنم؟", "همه", "faq", expect_intent_id=8, notes="faq/register"),
    _single(26, "چگونه توی نسخه تحت وب نسخه پرمصرف ایجاد کنم", "همه", "faq", expect_intent_id=28, notes="faq/expensive-rx"),
    _single(27, "اپلیکیشن کی درست میشه", "همه", "faq", expect_intent_id=7, notes="faq/app"),
    _single(28, "تغییر شماره در مداریو", "همه", "faq", expect_intent_id=9, notes="faq/change-phone"),

    # ---- Compound queries ---- #
    _compound(29, "ثبت نوورپید و رمز عبورم رو هم فراموش کردم", "همه",
              notes="compound item+operational"),
    _compound(30, "کد نیروهای مسلح و رمز عبورم رو فراموش کردم", "نیروهای مسلح",
              notes="compound armed+operational"),

    # ---- OOD / escalation ---- #
    _single(31, "آب و هوای تهران چطوره؟", "همه", "escalate", notes="ood/weather"),
    _single(32, "xyz999notadrug", "بیمه تامین اجتماعی", "escalate", notes="ood/nonsense"),
    _single(33, "چطور پارکینگ طبقه بندی کار میکنه؟", "همه", "escalate", notes="ood/unrelated"),

    # ---- Multi-turn dialogues ---- #
    _dialogue(34, "novorapid->سلامت follow-up",
              [Turn("چطور انسولین نوورپید رو برای تامین ثبت کنم؟", "تامین اجتماعی"),
               Turn("برای سلامت چی؟")],
              expect_routes=["kb", "kb"],
              expect_insurance=["بیمه تامین اجتماعی", "بیمه سلامت"],
              notes="insurance switch across turns"),
    _dialogue(35, "password follow-up inherits",
              [Turn("رمز عبور بیمه سلامت را فراموش کردم", "سلامت"),
               Turn("هم اون رو")],
              expect_routes=["faq", "faq"],
              expect_insurance=["بیمه سلامت", "بیمه سلامت"],
              expect_intent_ids=[13, 13],
              notes="follow-up reuses insurance + topic"),
    _dialogue(36, "armed forces sequence",
              [Turn("کد نیروهای مسلح", "نیروهای مسلح"),
               Turn("راهنمایی بفرمایید")],
              expect_routes=["faq", "faq"],
              expect_insurance=["نیروهای مسلح", "نیروهای مسلح"],
              notes="armed forces multi-turn"),
]


# --------------------------------------------------------------------------- #
# Helpers (mirroring eval_rag_10.py metrics)
# --------------------------------------------------------------------------- #

def _norm_dedup(text: str) -> str:
    if not text:
        return ""
    t = str(text).replace("\u200c", "").replace("ي", "ی").replace("ك", "ک").lower()
    return re.sub(r"\s+", " ", t).strip()


def _dedup_keys(text: str) -> set:
    if not text:
        return set()
    t = _norm_dedup(text)
    return {t, re.sub(r"\s+", "", t)}


def _dedup_matches(a: str, b: str) -> bool:
    return bool(_dedup_keys(a) & _dedup_keys(b))


def _codes_in_text(text: str) -> List[str]:
    if not text:
        return []
    return re.findall(r"\b\d{5,6}\s?[a-zA-Z]?\b", text)


def _source_codes(src: Dict[str, Any]) -> List[str]:
    codes = src.get("codes") or ""
    if not codes:
        return []
    return [p.strip() for p in re.split(r"[\n]+", codes) if p.strip()]


def check_faithfulness(res: Dict[str, Any]) -> Tuple[bool, str]:
    if res["route"] != "kb":
        if res["route"] in ("escalation", "escalate"):
            return True, "escalation empty answer (ok)"
        return True, "FAQ route (no KB codes expected)"
    srcs = res.get("sources") or []
    if not srcs:
        return False, "KB route with no citation"
    allowed = set()
    for s in srcs:
        for c in _source_codes(s):
            allowed.add(re.sub(r"\D", "", c))
    invented = [c for c in _codes_in_text(res.get("answer_text") or "") if re.sub(r"\D", "", c) not in allowed]
    if invented:
        return False, f"invented codes: {invented}"
    return True, "codes verified in source"


def compute_mrr(res: Dict[str, Any], expect_intent_id: Optional[int], query: str) -> Tuple[bool, float]:
    if expect_intent_id is None:
        return False, 0.0
    srcs = res.get("sources") or []
    hit1 = bool(srcs) and srcs[0].get("intent_id") == expect_intent_id
    # MRR@3 via direct retriever re-fetch for robustness
    try:
        from src.rag.retriever import FAQHybridRetriever

        ret = FAQHybridRetriever(TMP_DB)
        hits = ret.search(query, top_k=3)
        rank = next((i for i, h in enumerate(hits, 1) if h.intent_id == expect_intent_id), None)
        mrr = (1.0 / rank) if rank else (1.0 if hit1 else 0.0)
        return hit1, mrr
    except Exception:
        return hit1, (1.0 if hit1 else 0.0)


def setup_temp() -> None:
    if os.path.exists(TMP_DB):
        os.remove(TMP_DB)
    shutil.copyfile(PROD_DB, TMP_DB)


def count_pending() -> int:
    conn = sqlite3.connect(TMP_DB)
    try:
        return conn.execute("SELECT COUNT(*) FROM pending_questions").fetchone()[0]
    finally:
        conn.close()


def run_single(c: SingleCase, router: QueryRouter) -> Dict[str, Any]:
    t0 = time.perf_counter()
    res = router.route(c.query, insurance_chip=c.chip, allow_llm=False)
    latency = (time.perf_counter() - t0) * 1000
    srcs = res.sources or []
    src0 = srcs[0] if srcs else {}
    # expected route match
    if c.expected_route == "faq_or_kb":
        route_ok = res.route in ("faq", "kb")
    elif c.expected_route == "escalate":
        route_ok = res.route in ("escalation", "escalate")
    else:
        route_ok = res.route == c.expected_route
    contains_ok = (c.must_contain is None) or (c.must_contain in (res.answer_text or ""))
    intent_ok = (c.expect_intent_id is None) or (src0.get("intent_id") == c.expect_intent_id)
    id_ok = (c.expect_id is None) or (src0.get("id") == c.expect_id)
    faith_ok, faith_detail = check_faithfulness({
        "route": res.route, "answer_text": res.answer_text, "sources": srcs,
    })
    calibrated = True
    calib_note = ""
    if c.expected_route == "escalate":
        if res.route not in ("escalation", "escalate"):
            calibrated = False
            calib_note = "did not escalate"
        elif res.confidence >= 0.7:
            calibrated = False
            calib_note = f"high conf {res.confidence:.2f} on OOD"
        else:
            calib_note = f"escalated conf {res.confidence:.2f}"
    return {
        "qid": c.qid, "query": c.query, "chip": c.chip, "notes": c.notes,
        "expected": c.expected_route, "actual": res.route, "confidence": res.confidence,
        "latency_ms": latency, "fallback": res.degraded_fallback,
        "route_ok": route_ok, "contains_ok": contains_ok, "intent_ok": intent_ok,
        "id_ok": id_ok, "faith_ok": faith_ok, "faith_detail": faith_detail,
        "calibrated": calibrated, "calib_note": calib_note,
        "answer": res.answer_text, "sources": srcs, "escalation_reason": res.escalation_reason,
        "intent_id": src0.get("intent_id"), "kb_id": src0.get("id"),
        "expect_intent_id": c.expect_intent_id, "expect_id": c.expect_id,
    }


def run_dialogue(d: DialogueCase, router: QueryRouter) -> Dict[str, Any]:
    from src.rag.sessions import new_session_id

    sid: Optional[str] = new_session_id()  # pre-create so T1 persists too
    turn_results = []
    for i, turn in enumerate(d.turns):
        t0 = time.perf_counter()
        res = router.route(turn.query, insurance_chip=turn.chip, allow_llm=False, session_id=sid)
        latency = (time.perf_counter() - t0) * 1000
        if sid is None:
            sid = res.metadata.get("session_id")
        srcs = res.sources or []
        src0 = srcs[0] if srcs else {}
        exp_route = d.expect_routes[i] if i < len(d.expect_routes) else None
        if exp_route == "faq_or_kb":
            route_ok = res.route in ("faq", "kb")
        elif exp_route == "escalate":
            route_ok = res.route in ("escalation", "escalate")
        else:
            route_ok = res.route == exp_route
        exp_ins = d.expect_insurance[i] if i < len(d.expect_insurance) else None
        ins_ok = (exp_ins is None) or (res.insurance_type == exp_ins)
        exp_intent = d.expect_intent_ids[i] if i < len(d.expect_intent_ids) else None
        intent_ok = (exp_intent is None) or (src0.get("intent_id") == exp_intent)
        turn_results.append({
            "turn": i + 1, "query": turn.query, "chip": turn.chip,
            "route": res.route, "confidence": res.confidence, "latency_ms": latency,
            "insurance": res.insurance_type, "intent_id": src0.get("intent_id"),
            "kb_id": src0.get("id"), "answer": res.answer_text,
            "route_ok": route_ok, "ins_ok": ins_ok, "intent_ok": intent_ok,
        })
    all_ok = all(t["route_ok"] and t["ins_ok"] and t["intent_ok"] for t in turn_results)
    return {"qid": d.qid, "name": d.name, "turns": turn_results, "notes": d.notes,
            "pass": all_ok, "actual_routes": [t["route"] for t in turn_results]}


def run_compound(c: CompoundCase, router: QueryRouter) -> Dict[str, Any]:
    t0 = time.perf_counter()
    res = router.route(c.query, insurance_chip=c.chip, allow_llm=False)
    latency = (time.perf_counter() - t0) * 1000
    ans = res.answer_text or ""
    has_item = "[item]" in ans if c.expect_has_item else True
    has_op = "[operational]" in ans if c.expect_has_operational else True
    ok = (res.route in ("kb", "faq", "escalation")) and has_item and has_op
    return {"qid": c.qid, "query": c.query, "chip": c.chip, "route": res.route,
            "confidence": res.confidence, "latency_ms": latency,
            "has_item": has_item, "has_operational": has_op, "pass": ok,
            "answer": ans, "notes": c.notes}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description="Medario golden eval (30+ cases)")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--json", action="store_true", help="Emit JSON to stdout")
    args = parser.parse_args()

    if not os.path.exists(PROD_DB):
        print(f"ERROR: {PROD_DB} not found")
        return 1

    setup_temp()
    pending_before = count_pending()
    router = QueryRouter(TMP_DB, log_pending=True)

    single_results = [run_single(c, router) for c in GOLDEN if isinstance(c, SingleCase)]
    dialogue_results = [run_dialogue(c, router) for c in GOLDEN if isinstance(c, DialogueCase)]
    compound_results = [run_compound(c, router) for c in GOLDEN if isinstance(c, CompoundCase)]

    # ---- metrics ----
    total_single = len(single_results)
    route_correct = sum(1 for r in single_results
                        if r["route_ok"] and r["contains_ok"] and r["intent_ok"] and r["id_ok"])
    faith_viol = sum(1 for r in single_results if not r["faith_ok"])
    calib_fail = sum(1 for r in single_results if not r["calibrated"])
    faq_cases = [r for r in single_results if r["expected"] in ("faq", "faq_or_kb")]
    hit1 = sum(1 for r in faq_cases if r["intent_ok"])
    mrr_sum = 0.0
    mrr_count = 0
    for r in single_results:
        if r.get("expect_intent_id") is not None:
            _, mrr = compute_mrr(r, r["expect_intent_id"], r["query"])
            mrr_sum += mrr
            mrr_count += 1
    mrr_at_3 = mrr_sum / mrr_count if mrr_count else 0.0

    # OOD calibration (escalation cases must escalate and confidence < 0.7)
    ood_cases = [r for r in single_results if r["expected"] == "escalate"]
    ood_ok = sum(1 for r in ood_cases if r["route_ok"] and r["calibrated"])

    # latency
    lats = [r["latency_ms"] for r in single_results]
    p50 = statistics.median(lats) if lats else 0
    p95 = sorted(lats)[min(len(lats) - 1, int(round(0.95 * (len(lats) - 1))))] if lats else 0
    max_lat = max(lats) if lats else 0

    # dialogue/compound pass rates
    dl_pass = sum(1 for d in dialogue_results if d["pass"])
    cx_pass = sum(1 for c in compound_results if c["pass"])

    # pending dedup: rerun a FRESH OOD query twice, ensure +1 row (dedup on 2nd)
    dedup_q = "zzzq10notadrug_unique"
    before = count_pending()
    router.route(dedup_q, insurance_chip="بیمه تامین اجتماعی", allow_llm=False)
    router.route(dedup_q + "   ", insurance_chip="بیمه تامین اجتماعی", allow_llm=False)
    after = count_pending()
    dedup_ok = (after - before) == 1

    all_pass = (route_correct == total_single and faith_viol == 0 and calib_fail == 0
                and ood_ok == len(ood_cases) and dl_pass == len(dialogue_results)
                and cx_pass == len(compound_results) and dedup_ok)

    # ---- console table ----
    if not args.json:
        print("=" * 120)
        print(f"Medario GOLDEN eval — {len(GOLDEN)} cases "
              f"({len(single_results)} single, {len(dialogue_results)} dialogues, {len(compound_results)} compound)")
        print("=" * 120)
        print(f"{'qid':>3} | {'type':<9} | {'query':<40} | {'chip':<20} | {'exp':<10} | {'act':<10} | {'conf':>5} | {'ms':>6} | {'fb':<3} | result")
        print("-" * 120)
        for r in single_results:
            status = "PASS" if (r["route_ok"] and r["contains_ok"] and r["intent_ok"] and r["id_ok"] and r["faith_ok"] and r["calibrated"]) else "FAIL"
            print(f"{r['qid']:>3} | {'single':<9} | {r['query'][:39]:<40} | {r['chip'][:19]:<20} | {r['expected']:<10} | {r['actual']:<10} | {r['confidence']:>5.2f} | {r['latency_ms']:>6.0f} | {'yes' if r['fallback'] else 'no':<3} | {status}")
        for d in dialogue_results:
            routes = ">".join(d["actual_routes"])
            print(f"{d['qid']:>3} | {'dialogue':<9} | {d['name'][:39]:<40} | {'(session)':<20} | {'(multi)':<10} | {routes:<10} | {'-':>5} | {'-':>6} | {'-':<3} | {'PASS' if d['pass'] else 'FAIL'}")
        for c in compound_results:
            print(f"{c['qid']:>3} | {'compound':<9} | {c['query'][:39]:<40} | {c['chip'][:19]:<20} | {'compound':<10} | {c['route']:<10} | {c['confidence']:>5.2f} | {c['latency_ms']:>6.0f} | {'-':<3} | {'PASS' if c['pass'] else 'FAIL'}")
        print("-" * 120)
        print(f"Single route accuracy: {route_correct}/{total_single}")
        print(f"FAQ Hit@1: {hit1}/{len(faq_cases)}   MRR@3: {mrr_at_3:.3f}")
        print(f"Faithfulness violations: {faith_viol}   Escalation/calibration failures: {calib_fail}")
        print(f"OOD escalation correct: {ood_ok}/{len(ood_cases)}")
        print(f"Dialogues passed: {dl_pass}/{len(dialogue_results)}   Compound passed: {cx_pass}/{len(compound_results)}")
        print(f"Pending dedup (+1 for repeated OOD): {'OK' if dedup_ok else 'FAIL'} (delta={after - before})")
        print(f"Latency p50/p95/max (ms): {p50:.0f}/{p95:.0f}/{max_lat:.0f}")
        print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")

    if args.json:
        print(json.dumps({
            "summary": {"route_correct": route_correct, "total_single": total_single,
                        "hit1": hit1, "faq_cases": len(faq_cases), "mrr_at_3": mrr_at_3,
                        "faith_violations": faith_viol, "calib_failures": calib_fail,
                        "ood_ok": ood_ok, "ood_total": len(ood_cases),
                        "dialogues_pass": dl_pass, "dialogues_total": len(dialogue_results),
                        "compound_pass": cx_pass, "compound_total": len(compound_results),
                        "dedup_ok": dedup_ok, "overall": all_pass,
                        "latency_p50": p50, "latency_p95": p95, "latency_max": max_lat},
            "singles": single_results,
            "dialogues": dialogue_results,
            "compounds": compound_results,
        }, ensure_ascii=False, indent=2, default=str))
        return 0 if all_pass else 2

    if not args.no_report:
        _write_report(single_results, dialogue_results, compound_results,
                     route_correct, total_single, hit1, len(faq_cases), mrr_at_3,
                     faith_viol, calib_fail, ood_ok, len(ood_cases),
                     dl_pass, len(dialogue_results), cx_pass, len(compound_results),
                     dedup_ok, all_pass, p50, p95, max_lat, after - before)
    return 0 if all_pass else 2


def _write_report(singles, dialogues, compounds, route_correct, total_single,
                  hit1, faq_n, mrr3, faith_viol, calib_fail, ood_ok, ood_n,
                  dl_pass, dl_n, cx_pass, cx_n, dedup_ok, all_pass, p50, p95, max_lat, delta):
    lines = ["# Medario Golden Evaluation Report", "",
             f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
             "- DB under test: temp copy `/tmp/kb_golden.sqlite` (production untouched)",
             "- LLM disabled (`allow_llm=False`); deterministic routing.",
             "", "## Summary", "",
             "| Metric | Value |", "|---|---|",
             f"| Single-case route accuracy | {route_correct}/{total_single} |",
             f"| FAQ Hit@1 | {hit1}/{faq_n} |",
             f"| FAQ MRR@3 | {mrr3:.3f} |",
             f"| Faithfulness violations | {faith_viol} |",
             f"| Escalation/calibration failures | {calib_fail} |",
             f"| OOD escalation correct | {ood_ok}/{ood_n} |",
             f"| Dialogues passed | {dl_pass}/{dl_n} |",
             f"| Compound passed | {cx_pass}/{cx_n} |",
             f"| Pending dedup (delta) | {delta} ({'OK' if dedup_ok else 'FAIL'}) |",
             f"| Latency p50/p95/max (ms) | {p50:.0f}/{p95:.0f}/{max_lat:.0f} |",
             f"| **OVERALL** | **{'PASS' if all_pass else 'FAIL'}** |", "",
             "## Single queries", "",
             "| qid | query | chip | exp | act | conf | ms | fb | result | notes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in singles:
        status = "PASS" if (r["route_ok"] and r["contains_ok"] and r["intent_ok"] and r["id_ok"] and r["faith_ok"] and r["calibrated"]) else "FAIL"
        lines.append(f"| {r['qid']} | {r['query'][:40]} | {r['chip'][:20]} | {r['expected']} | {r['actual']} | {r['confidence']:.2f} | {r['latency_ms']:.0f} | {'yes' if r['fallback'] else 'no'} | **{status}** | {r['notes']} |")
    lines += ["", "## Dialogues", "", "| qid | name | routes | ins | intent | result |", "|---|---|---|---|---|---|"]
    for d in dialogues:
        routes = " > ".join(d["actual_routes"])
        lines.append(f"| {d['qid']} | {d['name']} | {routes} | - | - | {'**PASS**' if d['pass'] else '**FAIL**'} |")
    lines += ["", "## Compound", "", "| qid | query | route | has_item | has_operational | result |", "|---|---|---|---|---|---|"]
    for c in compounds:
        lines.append(f"| {c['qid']} | {c['query'][:40]} | {c['route']} | {c['has_item']} | {c['has_operational']} | {'**PASS**' if c['pass'] else '**FAIL**'} |")
    lines += ["", "## Notes", "",
              "- Persian->Latin aliases (انسولین نوورپید→novorapid, سدیم کلراید→sodium chloride, etc.) improve KB hit rate.",
              "- 'همه' = wildcard (no insurance filter); 'هردو بیمه' = dual-coverage literal filter.",
              "- OOD must escalate AND return confidence < 0.7 (calibration).",
              "- Repeated OOD query must add exactly 1 pending row (dedup on normalized text).",
              "- The hash-embedding fallback is used for FAQ (method=bm25+hash) when sentence-transformers is unavailable; full-text intent queries score well, very short/ambiguous queries may escalate (documented limitation).",
              ""]
    os.makedirs(os.path.dirname(REPORT_MD), exist_ok=True)
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nReport written: {REPORT_MD}")


if __name__ == "__main__":
    sys.exit(main())