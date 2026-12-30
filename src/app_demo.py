#!/usr/bin/env python3
"""Minimal Medario QA demo entrypoint (Gradio UI + CLI fallback).

Features
--------
* Insurance selector chips: تامین اجتماعی / سلامت / نیروهای مسلح / همه
* A toggle to inspect retrieved sources + fallback (``degraded_fallback``)
  metadata.
* Routes queries via :class:`src.rag.router.QueryRouter`:
  deterministic KB lookup, FAQ hybrid retrieval, or escalation.
* Never lets the LLM invent codes/search strings; when the local endpoint is
  offline we degrade to deterministic retrieval and surface ``degraded_fallback``.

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


def _format_result(res: RouterResult, show_sources: bool = True) -> str:
    """Render a RouterResult as human-readable text for the demo."""
    lines = []
    lines.append(f"Route: {res.route}")
    lines.append(
        f"Insurance: {res.insurance_type!r}"
        + (f" (error: {res.insurance_error!r})" if res.insurance_error else "")
    )
    lines.append(f"Confidence: {res.confidence:.3f}")
    if res.degraded_fallback:
        lines.append(f"Degraded fallback: YES - reason: {res.degraded_reason!r}")
    else:
        lines.append("Degraded fallback: no")
    if res.llm_invoked:
        lines.append("LLM invoked: yes (used only for bounded rephrase/hint)")
    else:
        lines.append("LLM invoked: no (pure deterministic retrieval)")
    if res.escalation_reason:
        lines.append(f"Escalation reason: {res.escalation_reason}")
    lines.append(f"Confidence: {res.confidence:.3f}")
    if res.pending_logged:
        lines.append("Logged to pending_questions (HITL review).")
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
        lines.append("")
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

    chips = list(INSURANCE_CHIPS.keys())  # includes 'همه'

    with gr.Blocks(title="Medario QA Demo") as demo:
        gr.Markdown(
            "## Medario QA Demo\n"
            "Pick an insurance chip, ask a question, and optionally inspect "
            "retrieved sources + fallback status."
        )
        with gr.Row():
            insurance = gr.Dropdown(
                choices=chips,
                value="همه",
                label="Insurance",
                info="تامین اجتماعی / سلامت / نیروهای مسلح / همه",
            )
        query_box = gr.Textbox(
            label="Question",
            placeholder="e.g. sodium chloride 0.9  |  رمز عبور بیمه سلامت را فراموش کردم",
        )
        show_sources = gr.Checkbox(
            value=True,
            label="Show retrieved sources + fallback metadata",
        )
        session_state = gr.State(value=None)  # keeps session_id across turns
        btn = gr.Button("Ask", variant="primary")
        output = gr.Textbox(label="Result", lines=22)
        session_box = gr.Textbox(label="Session ID (for continuity)", value="", interactive=False)

        def _on_query(q: str, chip: str, show: bool, sid: Optional[str]):
            text, new_sid = handle_query(
                q,
                insurance_chip=chip,
                show_sources=show,
                db_path=db_path,
                allow_llm=False,  # deterministic by default in demo
                session_id=sid,
            )
            return text, new_sid, new_sid or ""

        btn.click(
            _on_query,
            inputs=[query_box, insurance, show_sources, session_state],
            outputs=[output, session_state, session_box],
        )
        query_box.submit(
            _on_query,
            inputs=[query_box, insurance, show_sources, session_state],
            outputs=[output, session_state, session_box],
        )

    return demo


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Medario QA demo (CLI/Gradio)")
    parser.add_argument("--db", default="data/processed/kb.sqlite")
    parser.add_argument("--query", default=None, help="Ask a question (CLI mode)")
    parser.add_argument("--insurance-chip", default=None, choices=list(INSURANCE_CHIPS.keys()))
    parser.add_argument("--no-sources", action="store_true", help="Hide sources/metadata")
    parser.add_argument("--gradio", action="store_true", help="Launch Gradio UI")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args(argv)

    if args.gradio:
        demo = build_gradio_app(args.db)
        demo.launch(server_name=args.server_name, server_port=args.server_port)
        return 0

    if args.query:
        text, _sid = handle_query(
            args.query,
            insurance_chip=args.insurance_chip,
            show_sources=not args.no_sources,
            db_path=args.db,
            allow_llm=False,
        )
        print(text)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())