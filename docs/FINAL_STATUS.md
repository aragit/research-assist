# Medario QA Bot — Final Status (Days 11–14)

This document summarizes architecture, operation, known limitations, and next
steps after the evaluation/hardening/packaging work (Days 11–14).

## Architecture

```
 raw .xlsx  ->  src/ingest/build_kb.py  ->  data/processed/kb.sqlite
                                                   |
                          +------------------------+----------------------------+
                          |                             |                            |
                  src/rag/retriever.py        src/rag/router.py            src/rag/hitl.py
                  (kb_lookup + FAQHybrid)   (routing/escalation/        (HITL schema, PII strip,
                                           sessions, follow-ups)        full-record logging)
                          |                             |                            |
                          +--------> QueryRouter <------+----------------------------+
                                          |
                        src/llm/client.py  (optional OpenAI-compatible LLM,
                        gpu_vllm | cpu_llamacpp, health/strict-JSON fallback)
```

- **Deterministic KB**: `kb_lookup` (SQL + RapidFuzz), filtered by insurance
  (`همه` = wildcard, `هردو بیمه` = dual-coverage literal). Persian→Latin aliases
  improve drug/test matching.
- **Hybrid FAQ**: BM25 + embeddings (`BAAI/bge-m3` when torch/GPU available,
  else a deterministic hash embedding → `bm25+hash`), returning parent
  `answer_text` + confidence + method.
- **Router**: escalates on low confidence/no hit/unsupported-or-missing
  insurance/Armed Forces gap; handles compound queries and multi-turn
  follow-ups (insurance inheritance/switching); optional session store.
- **HITL**: `pending_questions` full records (session, slots, recent turns,
  confidence, reason); `scripts/hitl_approve.py` strips PII, inserts into
  `faq_intent`/`items_catalog`, marks resolved, re-indexes.
- **Sessions**: SQLite `sessions` table (last 10 turns, slots, updated_at),
  optional persistence (created on demand).

## Operating

- Build KB: `.venv/bin/python -m src.ingest.build_kb --items ... --faq ... --out data/processed/kb.sqlite`
- Readiness: `.venv/bin/python -m src.rag.router --readiness`
- Ask (CLI): `.venv/bin/python -m src.rag.router --query "..." --insurance-chip "..."`
- Demo: `.venv/bin/python -m src.app_demo --gradio` or `./scripts/run_bot.sh --gpu|--cpu [--gradio]`
- LLM server: `./scripts/run_llm.sh gpu_vllm|cpu_llamacpp`
- HITL: `scripts/hitl_approve.py list|answer|approve ...` (use a temp `--db` for experiments)
- Docker: `docker compose --profile cpu_llamacpp|gpu_vllm up bot` (or run scripts)
- Evals (headless, temp DBs only):
  - `.venv/bin/python scripts/eval_rag_10.py --extended` (10-case + HITL + multi-turn)
  - `.venv/bin/python scripts/eval_golden.py` (36-case golden)
  - `.venv/bin/python verify.py` (unit/integration)

## Test status (as of this doc)

- `eval_rag_10.py --extended`: HITL 10/10, multi-turn 12/12, 10-query 10/10.
- `eval_golden.py`: 36/36 (31 single + 3 dialogues + 2 compound) PASS; FAQ
  Hit@1 13/13, MRR@3 1.000; 0 faithfulness violations; OOD calibration OK;
  pending dedup OK.
- `verify.py`: 16/16.
- Production `data/processed/kb.sqlite` is not modified by any eval/demo (temp
  copies). Manual cleanup of test artifacts leaves the Day-3 seed intact.

## Known limitations

- **Embeddings**: `sentence-transformers`/`torch` are not installed by default;
  the FAQ retriever uses the deterministic hash embedding (`bm25+hash`). This is
  strong for full-text Persian intent queries but less precise for very short or
  ambiguous queries (some English-only terms that map to Persian KB text, e.g.
  bare `sonography`, may escalate). Install the optional embedding stack for
  `BAAI/bge-m3` on GPU for better semantic recall.
- **English→Persian KB**: aliases cover common drugs/tests, but a few English
  queries that only exist as Persian KB text may still escalate; prefer the
  Persian phrasing or the full FAQ intent.
- **LLM endpoint**: offline is expected in the sandbox; routing/retrieval is
  fully functional without it (deterministic path). The LLM is only a bounded
  hint and never fabricates codes.
- **Session store**: persisted in the KB SQLite file (`sessions` table). For
  multi-instance deployments, move it to a shared store (Redis/Postgres).
- **Follow-up heuristics**: pattern-based; novel phrasings may not trigger
  carry-over/switch and will escalate (safe default) rather than guess.

## Next possible improvements

1. Add `sentence-transformers`/GPU to the default image or an optional embedding
   service for `bge-m3`; tune BM25+embedding weighting.
2. Expand `TERM_ALIASES` / FAQ keywords and add a tiny alias test set; consider
   a translation step for English FAQ queries.
3. Replace the `sessions` SQLite table with a shared store for horizontal scale.
4. Add a FastAPI/HTTP server wrapping `QueryRouter` (session via cookie/header)
   alongside the Gradio UI.
5. Add per-intent evaluation reports and CI wiring for the golden suite.
6. Richer escalation UI in the Gradio demo (inline approve/reject) and audit
   logs.

## Packaging summary

- `requirements.txt` (core + optional embeddings), `.env.example` (fully
  documented), `Dockerfile` + `docker-compose.yml` (bot + `vllm`/`llamacpp`
  profiles), `scripts/run_bot.sh` / `scripts/run_llm.sh`, `README.md`.
- Dual runtime `gpu_vllm` / `cpu_llamacpp` supported via `config/runtime.py`
  and env; both profiles verified (LLM offline is fine for deterministic use).
- Production KB protected: all evals/demos use temp copies; a readiness check
  verifies the KB is intact.