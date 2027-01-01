#!/usr/bin/env python3
"""Regression tests for Medario QA bot app demo (Phase 4 hardening)."""

from __future__ import annotations

import re
from src.app_demo import build_gradio_app, handle_query
from config.runtime import load_runtime_config, runtime_mode, degraded_mode


def test_build_gradio_app_wires_outputs_without_none():
    import inspect
    from src.app_demo import build_gradio_app

    src = inspect.getsource(build_gradio_app)

    # Original bug: outputs=[..., None] raised AttributeError on click.
    assert "outputs=[output, None]" not in src
    # Session must be gr.State, not a plain string.
    assert "gr.State" in src
    # ask() must be wrapped so errors never leave stale output.
    assert "except Exception" in src
    # Building must succeed.
    app = build_gradio_app()
    assert app is not None
    assert hasattr(app, "launch")


def test_consecutive_queries_have_distinct_query_ids():
    t1, _ = handle_query("مداریو پیام میده به هیچ بیمه ای متصل نیستم", "همه")
    t2, _ = handle_query("الان فقط بیمه سلامت رو نسخ رو ارسال می‌کنه", "همه")
    q1 = re.search(r"Query ID:\s*(\S+)", t1).group(1)
    q2 = re.search(r"Query ID:\s*(\S+)", t2).group(1)
    assert q1 != q2


def test_mode_badges_never_unknown_or_duplicated():
    cfg = load_runtime_config()
    assert "unknown" not in runtime_mode(cfg).lower()
    assert "unknown" not in degraded_mode(cfg).lower()
    assert "+deterministic_only" not in runtime_mode(cfg)
    assert "+deterministic_only" not in degraded_mode(cfg)


def test_card_has_no_duplicate_or_raw_json():
    t, _ = handle_query("الان فقط بیمه سلامت رو نسخ رو ارسال می‌کنه", "همه")
    assert t.count("Answer:") == 1
    assert t.count("Confidence:") == 1
    assert "Sources / citations" not in t
    assert '"answer_text"' not in t
    assert "Source IDs: ?" not in t
    assert "Source IDs: 12" in t
