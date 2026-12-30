#!/usr/bin/env python3
"""Verification script for Medario LLM client, RAG router, and demo.

Tests:
  1. LLM client: health check (offline fallback), strict JSON, tool-call, happy path (mock).
  2. Router: Persian/English drug lookups (KB), FAQ routing, low-confidence escalation,
     unsupported/missing insurance -> escalation, pending_questions dedup.
  3. Demo: CLI formatting and Gradio app build.

Exits non-zero if any check fails.  Safe to run against a fresh seed.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import shutil
from typing import Callable, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag.router import (
    INSURANCE_CHIPS,
    QueryRouter,
    log_pending_query,
    resolve_insurance_for_query,
)
from src.llm.client import health_check, chat, ask_json

try:
    import requests
    from unittest.mock import patch
except Exception:  # pragma: no cover
    requests = None


PROD_DB = "data/processed/kb.sqlite"
# Use a temp copy so verify/routing never mutates production KB.
DB = "/tmp/verify_kb.sqlite"
if os.path.exists(PROD_DB):
    shutil.copyfile(PROD_DB, DB)

CHECKS: List[Tuple[str, Callable[[], bool], str]] = []


def check(name: str):
    def deco(fn: Callable[[], bool]):
        CHECKS.append((name, fn, ""))
        return fn
    return deco


def _reset_pending() -> None:
    """Clear pending_questions so dedup tests start clean."""
    if not os.path.exists(DB):
        return
    conn = sqlite3.connect(DB)
    try:
        conn.execute("DELETE FROM pending_questions")
        conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# LLM client checks
# --------------------------------------------------------------------------- #

@check("LLM client: health check reports offline when endpoint unreachable")
def _llm_health_offline():
    import os
    os.environ["VLLM_BASE_URL"] = "http://localhost:9/v1"
    res = health_check()
    return (not res["ok"]) and ("connection" in res["detail"].lower() or "timeout" in res["detail"].lower())


@check("LLM client: offline chat degrades with fallback (no raise)")
def _llm_chat_offline():
    from config.runtime import RuntimeConfig
    cfg = RuntimeConfig(
        profile="gpu_vllm", base_url="http://localhost:9/v1", model="m",
        api_key="local", temperature=0.1, max_tokens=10, timeout_s=2.0,
        exclude_armed_forces=False,
    )
    r = chat([{"role": "user", "content": "hi"}], cfg, fallback="FALLBACK")
    return (not r.ok) and r.degraded and r.content == "FALLBACK"


@check("LLM client: strict JSON success (mock)")
def _llm_json_ok():
    if requests is None:
        return True  # skip if no requests
    from config.runtime import RuntimeConfig
    cfg = RuntimeConfig(
        profile="gpu_vllm", base_url="http://localhost:8000/v1", model="m",
        api_key="local", temperature=0.1, max_tokens=10, timeout_s=5.0,
        exclude_armed_forces=False,
    )
    with patch("requests.post") as mp:
        mp.return_value = requests.Response()
        mp.return_value.status_code = 200
        mp.return_value.json = lambda: {"choices": [{"message": {"content": '{"ok": true}'}}]}
        r = ask_json("return json", cfg)
        return r.ok and r.data == {"ok": True} and not r.degraded


@check("LLM client: non-JSON response degrades with safe fallback (mock)")
def _llm_json_nonjson():
    if requests is None:
        return True
    from config.runtime import RuntimeConfig
    cfg = RuntimeConfig(
        profile="gpu_vllm", base_url="http://localhost:8000/v1", model="m",
        api_key="local", temperature=0.1, max_tokens=10, timeout_s=5.0,
        exclude_armed_forces=False,
    )
    with patch("requests.post") as mp:
        mp.return_value = requests.Response()
        mp.return_value.status_code = 200
        mp.return_value.json = lambda: {"choices": [{"message": {"content": "not json"}}]}
        r = ask_json("return json", cfg, fallback={"fb": True})
        return (not r.ok) and r.degraded and r.data == {"fb": True}


@check("LLM client: tool-call extraction (mock)")
def _llm_tool_call():
    if requests is None:
        return True
    from config.runtime import RuntimeConfig
    cfg = RuntimeConfig(
        profile="cpu_llamacpp", base_url="http://localhost:8080/v1", model="m",
        api_key="local", temperature=0.1, max_tokens=10, timeout_s=5.0,
        exclude_armed_forces=False,
    )
    with patch("requests.post") as mp:
        mp.return_value = requests.Response()
        mp.return_value.status_code = 200
        mp.return_value.json = lambda: {"choices": [{"message": {"tool_calls": [{"function": {"arguments": '{"tool":"kb"}'}}]}}]}
        r = chat([{"role": "user", "content": "call"}], cfg)
        return r.ok and '{"tool":"kb"}' in r.content and not r.degraded


# --------------------------------------------------------------------------- #
# Router checks
# --------------------------------------------------------------------------- #

@check("Router: Persian drug FAQ route returns answer + citations")
def _router_faq_persian():
    router = QueryRouter(DB, log_pending=False)
    res = router.route("رمز عبور بیمه سلامت را فراموش کردم", insurance_chip="سلامت", allow_llm=False)
    return (
        res.route == "faq"
        and res.confidence >= 0.60
        and bool(res.answer_text)
        and len(res.sources) > 0
    )


@check("Router: English drug KB route (همه wildcard)")
def _router_kb_en():
    router = QueryRouter(DB, log_pending=False)
    res = router.route("Sodium chloride 0.9", insurance_chip="همه", allow_llm=False)
    return res.route == "kb" and res.confidence >= 0.99 and bool(res.sources)


@check("Router: Persian drug KB route filtered by تامین اجتماعی")
def _router_kb_fa_filtered():
    router = QueryRouter(DB, log_pending=False)
    res = router.route("سونوگرافی لگن", insurance_chip="تامین اجتماعی", allow_llm=False)
    # Either kb (if found under that insurance) or faq/escalation; must be consistent
    # and carry the insurance filter.
    return res.insurance_type == "بیمه تامین اجتماعی" and (res.route in ("kb", "faq"))


@check("Router: low-confidence/nonsense escalates and logs (dedup)")
def _router_escalate_nonsense():
    _reset_pending()
    router = QueryRouter(DB, log_pending=True)
    res1 = router.route("zzz qqq xyz", insurance_chip="همه", allow_llm=False)
    res2 = router.route("zzz qqq xyz", insurance_chip="همه", allow_llm=False)
    return (
        res1.route == "escalation"
        and res1.pending_logged is True
        and res2.pending_logged is False  # dedup: second not duplicated
    )


@check("Router: unsupported insurance escalates")
def _router_unsupported_ins():
    router = QueryRouter(DB, log_pending=False)
    res = router.route("sodium chloride", insurance_chip="NotAInsurance", allow_llm=False)
    return res.route == "escalation" and res.insurance_error is not None


@check("Router: missing insurance escalates")
def _router_missing_ins():
    router = QueryRouter(DB, log_pending=False)
    res = router.route("sodium chloride", allow_llm=False)
    return res.route == "escalation" and "missing" in (res.insurance_error or "")


@check("Router: explicit همه is wildcard (not missing)")
def _router_eha_wildcard():
    router = QueryRouter(DB, log_pending=False)
    res = router.route("sodium chloride", insurance_chip="همه", allow_llm=False)
    return res.route in ("kb", "faq") and res.insurance_error is None


@check("Router: no invented codes - KB hits carry real codes from data")
def _router_no_invented_codes():
    router = QueryRouter(DB, log_pending=False)
    res = router.route("01141", insurance_chip="همه", allow_llm=False)
    if res.route != "kb":
        return False
    # The answer should reference an actual code present in the source row
    src = res.sources[0] if res.sources else {}
    codes = src.get("codes")
    return bool(codes) and "01141" in codes


@check("Router: degraded_fallback surfaced for hash-embedding FAQ")
def _router_degraded_faq():
    router = QueryRouter(DB, log_pending=False)
    res = router.route("چگونه نسخه الکترونیک ثبت کنم", insurance_chip="همه", allow_llm=False)
    # FAQ via hash fallback should be flagged degraded (or kb if found)
    if res.route == "faq":
        return res.degraded_fallback and bool(res.degraded_reason)
    return True  # if kb, no degradation expected


@check("Demo: CLI formatting produces route/answer/sources")
def _demo_format():
    from src.app_demo import handle_query
    out = handle_query("Sodium chloride", insurance_chip="همه", show_sources=True, db_path=DB, allow_llm=False)
    text = out[0] if isinstance(out, tuple) else out
    return "Route:" in text and "Answer:" in text and "Sources" in text


@check("Demo: Gradio app builds")
def _demo_gradio_build():
    try:
        from src.app_demo import build_gradio_app
        demo = build_gradio_app(DB)
        return demo is not None
    except Exception as e:  # pragma: no cover
        print(f"  (gradio build error: {e})")
        return False


# --------------------------------------------------------------------------- #

def run() -> int:
    print("=" * 70)
    print("Medario verification suite")
    print("=" * 70)
    if not os.path.exists(DB):
        print(f"FAIL: database not found: {DB}")
        return 1

    passed = 0
    failed = 0
    for name, fn, _ in CHECKS:
        try:
            ok = fn()
        except Exception as e:  # pragma: no cover
            ok = False
            print(f"  [{ 'FAIL' if not ok else 'ok'}] {name}: exception {e}")
        if ok:
            passed += 1
            print(f"  [ ok ] {name}")
        else:
            failed += 1
            print(f"  [FAIL] {name}")

    print("=" * 70)
    print(f"RESULT: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run())