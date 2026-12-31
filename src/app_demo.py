#!/usr/bin/env python3
"""Minimal Medario QA demo entrypoint (Gradio UI + CLI fallback).

Features
--------
* Insurance selector chips:تامین اجتماعی / سلامت / نیروهای مسلح / همه
* A toggle to inspect retrieved sources + fallback (``degraded_fallback``)
  metadata.
* Routes queries via :class:`src.rag.router.QueryRouter`:
  deterministic KB lookup, FAQ hybrid retrieval, or escalation.
* Never lets the LLM invent codes/search strings; when the local endpoint is
  offline we degrade to deterministic retrieval and surface ``degraded_fallback``.
* Phase 4 transparency: runtime mode badge, degraded mode badge, confidence,
  source IDs, and cross-insurance mismatch warnings.

Run the Gradio UI::

    python -m src.app_demo --gradio

Or use the CLI::

    python -m src.app_demo --query "sodium chloride" --insurance-chip "همه"
    python -m src.app_demo --query "رمز عبور ... را فراموش کردم" --insurance-chip "سلامت"
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from src.rag.router import (
    INSURANCE_CHIPS,
    QueryRouter,
    RouterResult,
)
from config.runtime import (
    runtime_mode,
    RuntimeConfig,
)


def _format_result(res: RouterResult, show_sources: bool = True) -> str:
    """Render a RouterResult as human-readable text for the demo."""
    lines = []

    lines.append(f"Route: {res.route}")
    lines.append(
        f"Insurance: {res.insurance_type!r}"
        + (f" (error: {res.insurance_error!r})" if res.insurance_error else "")
    )
    lines.append(f"Confidence: {res.confidence:.3f}")
    # Phase 4: runtime mode badge
    if hasattr(res, "_runtime_config") and res._runtime_config:
        lines.append(f"Mode: {runtime_mode(res._runtime_config)}")
    else:
        lines.append("Mode: unknown")
    # Phase 4: degraded mode badge
    if res.degraded_fallback:
        lines.append(f"Degraded fallback: YES - reason: {res.degraded_reason!r}")
    lines.append(f"Degraded mode: {degraded_mode(res._runtime_config) if hasattr(res, '_runtime_config') and res._runtime_config else 'unknown'}")
    if res.llm_invoked:
        lines.append("LLM invoked: yes (used only for bounded rephrase/hint)")
    else:
        lines.append("LLM invoked: no (pure deterministic retrieval)")
    if res.escalation_reason:
        lines.append(f"Escalation reason: {res.escalation_reason}")
    lines.append(f"Confidence: {res.confidence:.3f}")
    # Phase 4: source IDs and mismatch warnings
    if show_sources and res.sources:
        lines.append(f"Sources / citations:")
        for i, s in enumerate(res.sources, 1):
            lines.append(f"  [{i}] {json.dumps(s, ensure_ascii=False, default=str)}")
    if res.cross_insurance_mismatch or res.insurance_mismatch_warning:
        cim = res.insurance_mismatch_warning or ""
        lines.append(f"Cross-insurance mismatch: {cim}")
    if res.metadata.get("session_id"):
        lines.append(f"Session: {res.metadata['session_id'][:12]}…")

    lines.append("")

    lines.append("Answer:")
    lines.append(res.answer_text or "(none - escalating)")

    if show_sources and res.sources:
        lines.append("")
        lines.append("Sources / citations:")
        for i, s in enumerate(res.sources, 1):
            lines.append(f"  [{i}] {json.dumps(s, ensure_ascii=False, default=str)}")

    if res.metadata:
        lines.append(f"Metadata: {json.dumps(res.metadata, ensure_ascii=False, default=str)}")

    return "\n".join(lines)


def handle_query(
    query: str,
    insurance_chip: Optional[str] = None,
    show_sources: bool = True,
    db_path: str = "data/processed/kb.sqlite",
    allow_llm: bool = False,
    session_id: Optional[str] = None,
) -> "tuple[str, Optional[str]]":
    """Entry point used by both the Gradio UI and the CLI.

    Returns (rendered_text, session_id).  When ``session_id`` is provided (or
    returned from a prior turn) the exchange is appended to that session so
    follow-ups inherit insurance/topic and escalations carry context.
    """
    if not query or not str(query).strip():
        return "Please enter a question.", session_id

    router = QueryRouter(db_path, log_pending=True)
    res = router.route(
        query,
        insurance_chip=insurance_chip,
        allow_llm=allow_llm,
        session_id=session_id,
    )
    new_sid = res.metadata.get("session_id") or session_id
    return _format_result(res, show_sources=show_sources), new_sid


def build_gradio_app(db_path: str = "data/processed/kb.sqlite"):
    """Build and return a Gradio interface (blocks)."""
    import gradio as gr  # imported lazily so CLI works without gradio

    with gr.Blocks() as demo:
        gr.Markdown("# Medario QA Bot")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Insurance selector")
                insurance_chip = gr.Radio(
                    choices=list(INSURANCE_CHIPS.keys()),
                    value="همه",
                )
                query = gr.Textbox(label="Your question")
                submit = gr.Button("Submit")

            with gr.Column():
                gr.Markdown("### Results")
                output = gr.Textbox(label="Response", lines=10)

        def ask(q, chip):
            text, sid = handle_query(q, chip)
            return text, sid

        submit.click(ask, [query, insurance_chip], [output, None])
        query.focus()

    return demo


def main(argv: Optional[list] = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Medario QA bot CLI")
    parser.add_argument("--query", default=None, help="Ask a question")
    parser.add_argument("--insurance-chip", default=None, choices=list(INSURANCE_CHIPS.keys()))
    parser.add_argument("--show-sources", action="store_true", help="Show source citations")
    parser.add_argument("--gradio", action="store_true", help="Launch Gradio UI")
    args = parser.parse_args(argv)

    if args.gradio:
        demo = build_gradio_app()
        demo.launch()
        return 0

    if not args.query:
        parser.error("--query is required unless --gradio is used")

    res_text, sid = handle_query(args.query, args.insurance_chip, show_sources=args.show_sources)
    print(res_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())