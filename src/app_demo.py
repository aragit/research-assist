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
import uuid
from typing import Optional

from src.rag.router import (
    INSURANCE_CHIPS,
    QueryRouter,
    RouterResult,
)
from config.runtime import (
    RuntimeConfig,
    runtime_mode,
    degraded_mode,
    load_runtime_config,
)


def _format_result(res: RouterResult, show_sources: bool = True, mode: str = "unknown", degraded: str = "unknown") -> str:
    """Render a RouterResult as clean executive output (NO raw JSON dumps).

    Displays: Answer, Route, Insurance, Confidence, Mode, Degraded mode,
    Source IDs, query_id, and cross-insurance mismatch warnings.
    """
    lines = []

    lines.append(f"Answer: {res.answer_text or '(none - escalating)'}")
    lines.append(f"Route: {res.route}")
    lines.append(
        f"Insurance: {res.insurance_type!r}"
        + (f" (error: {res.insurance_error!r})" if res.insurance_error else "")
    )
    lines.append(f"Confidence: {res.confidence:.3f}")
    # Phase 4: mode badges wired directly from config.runtime
    lines.append(f"Mode: {mode}")
    # Phase 4: degraded mode badge
    if res.degraded_fallback:
        lines.append(f"Degraded fallback: YES - reason: {res.degraded_reason!r}")
    lines.append(f"Degraded mode: {degraded}")
    if res.llm_invoked:
        lines.append("LLM invoked: yes (used only for bounded rephrase/hint)")
    else:
        lines.append("LLM invoked: no (pure deterministic retrieval)")
    if res.escalation_reason:
        lines.append(f"Escalation reason: {res.escalation_reason}")
    lines.append(f"Confidence: {res.confidence:.3f}")

    # Phase 4: source IDs and mismatch warnings
    if show_sources and res.sources:
        lines.append(f"Source IDs: {', '.join(str(s.get('id', '?')) for s in res.sources)}")
    if res.cross_insurance_mismatch or res.insurance_mismatch_warning:
        cim = res.insurance_mismatch_warning or ""
        lines.append(f"Cross-insurance mismatch: {cim}")

    # Session & query metadata
    if res.metadata.get("session_id"):
        lines.append(f"Session: {res.metadata['session_id'][:12]}…")
    if res.metadata.get("query_id"):
        lines.append(f"Query ID: {res.metadata['query_id']}")

    lines.append("")

    lines.append("Answer:")
    lines.append(res.answer_text or "(none - escalating)")

    if show_sources and res.sources:
        lines.append("")
        lines.append("Sources / citations:")
        for i, s in enumerate(res.sources, 1):
            lines.append(f"  [{i}] {json.dumps(s, ensure_ascii=False, default=str)}")

    if res.metadata:
        # Only surface non-PII metadata fields
        m = res.metadata
        meta_parts = []
        if "kb_version" in m:
            meta_parts.append(f"kb_version={m['kb_version']}")
        lines.append(f"Metadata: {', '.join(meta_parts) if meta_parts else 'none'}")

    return "\n".join(lines)


def handle_query(
    query: str,
    insurance_chip: Optional[str] = None,
    show_sources: bool = True,
    db_path: str = "data/processed/kb.sqlite",
    allow_llm: bool = False,
    session_id: Optional[str] = None,
) -> "tuple[str, str]":
    """Entry point used by both the Gradio UI and the CLI.

    Returns (rendered_text, new_session_id).  When ``session_id`` is not
    provided a fresh session is created per call (no state persistence between
    queries), ensuring each query starts clean.

    The rendered text is an executive summary — no raw answer_text dumps,
    no JSON blobs, just the key fields a clinician needs at a glance.
    """
    if not query or not str(query).strip():
        return "Please enter a question.", str(uuid.uuid4().hex)

    from config.runtime import load_runtime_config
    runtime_cfg = load_runtime_config()
    router = QueryRouter(db_path, log_pending=True, runtime_config=runtime_cfg)
    try:
        res = router.route(
            query,
            insurance_chip=insurance_chip,
            allow_llm=allow_llm,
            session_id=session_id,
        )
        new_sid = res.metadata.get("session_id") or str(uuid.uuid4().hex)
        mode = runtime_mode(runtime_cfg)
        degraded = degraded_mode(runtime_cfg)
        rendered = _format_result(res, show_sources=show_sources, mode=mode, degraded=degraded)
        return rendered, new_sid
    except Exception as e:
        # Phase 4: never silently leave previous answer frozen on screen.
        # Return a clear formatted error string so the UI can replace it.
        error_text = f"""\
Error processing query.

Route: escalation
Insurance: unknown
Confidence: 0.000
Mode: {runtime_mode(runtime_cfg)}
Degraded mode: {degraded_mode(runtime_cfg)}
Source IDs: none
Cross-insurance mismatch: none
Session: fresh
Query ID: {uuid.uuid4().hex}
Answer: Error: {str(e)[:200]}
"""

        return error_text, str(uuid.uuid4().hex)


def build_gradio_app(db_path: str = "data/processed/kb.sqlite"):
    """Build and return a Gradio interface (blocks)."""
    import gradio as gr  # imported lazily so CLI works without gradio

    with gr.Blocks() as demo:
        gr.Markdown("# Medario QA Bot")

        # Executive output area (persistent, updated per query)
        output = gr.Textbox(label="Response", lines=12, interactive=False)

        # Session state (persistent per Gradio session, fresh on reload)
        session_state = gr.State(None)

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Insurance selector")
                insurance_chip = gr.Radio(
                    choices=list(INSURANCE_CHIPS.keys()),
                    value="همه",
                )
                query = gr.Textbox(label="Your question")
                with gr.Row():
                    submit = gr.Button("Submit")
                    clear = gr.Button("Clear / New query")

            with gr.Column():
                gr.Markdown("### Results")

        def ask(q, chip, sid):
            try:
                text, sid_out = handle_query(q, chip, session_id=sid)
                return text, sid_out
            except Exception as e:
                # Phase 4: never silently leave previous answer frozen on screen.
                # Return a clear formatted error string so the UI can replace it.
                from config.runtime import load_runtime_config
                runtime_cfg = load_runtime_config()
                error_text = f"""\
Error processing query.

Route: escalation
Insurance: unknown
Confidence: 0.000
Mode: {runtime_mode(runtime_cfg)}
Degraded mode: {degraded_mode(runtime_cfg)}
Source IDs: none
Cross-insurance mismatch: none
Session: fresh
Query ID: {uuid.uuid4().hex}
Answer: Error: {str(e)[:200]}
"""
                return error_text, str(uuid.uuid4().hex)

        # Submit query
        submit.click(
            fn=ask,
            inputs=[query, insurance_chip, session_state],
            outputs=[output, session_state],
        )

        # Clear / New query button — resets query, output, and starts a fresh session
        clear.click(
            fn=lambda: (gr.update(value=""), gr.update(value=""), None),
            inputs=[],
            outputs=[query, output, session_state],
        )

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

    res_text, sid = handle_query(args.query, args.insurance_chip)
    print(res_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())