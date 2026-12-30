# Medario QA Bot

A Persian/English medical-retrieval QA bot over a SQLite knowledge base (KB),
with an optional local LLM (vLLM / llama.cpp), deterministic + hybrid retrieval,
human-in-the-loop (HITL) memory, and multi-turn session support.

- **Deterministic KB path** (SQL + RapidFuzz, filtered by insurance) for
  drug/exam/code lookups, including the dual-coverage `هردو بیمه` and wildcard
  `همه` (all) selectors.
- **Hybrid FAQ path** (BM25 + multilingual embeddings, defaulting to
  `BAAI/bge-m3` on GPU with a lightweight hash-embedding CPU fallback).
- **Router** that escalates (low confidence / no hit / unsupported-or-missing
  insurance / Armed Forces item not found) and can answer compound queries.
- **HITL memory** (`pending_questions`) with full escalation context
  (session, slots, recent turns) and an approval CLI that strips PII, inserts
  into the correct table, marks resolved, and triggers incremental re-index.
- **Multi-turn session memory** (SQLite `sessions`) with insurance inheritance
  and follow-up switching.

---

## Repository layout

```
config/runtime.py          # RuntimeConfig + load_runtime_config (dual profile)
src/
  llm/client.py            # OpenAI-compatible client (health check, strict JSON/tool-call fallback)
  rag/
    retriever.py           # kb_lookup (SQL+RapidFuzz) + FAQHybridRetriever (BM25+embeddings)
    router.py              # QueryRouter (routing, escalation, sessions, follow-ups, readiness)
    sessions.py            # SQLite session store (last N turns, slots)
    hitl.py                # HITL schema/migration, PII stripping, full-record logging
    followups.py           # follow-up/compound pattern resolution + Persian<->Latin aliases
  ingest/build_kb.py       # build data/processed/kb.sqlite from the raw .xlsx
  app_demo.py              # CLI/Gradio demo (insurance chips, sources, session continuity)
scripts/
  eval_rag_10.py           # 10-case regression + HITL + multi-turn suites (--hitl/--multiturn/--extended)
  eval_golden.py           # 36-case golden suite (singles, dialogues, compound; --extended)
  hitl_approve.py          # HITL list/answer/approve CLI (PII strip, insert, resolve, reindex)
  run_bot.sh               # run the bot CLI/Gradio with --gpu/--cpu
  run_llm.sh               # start the LLM server (vLLM / llama.cpp)
data/processed/kb.sqlite   # the built KB (production; evals/demos use temp copies)
docs/                      # design notes + reports + FINAL_STATUS.md
```

---

## Quick start

```bash
# 1) Environment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2) (Optional) build the KB from the raw .xlsx sources
.venv/bin/python -m src.ingest.build_kb \
  --items "data/raw/اقلام (1).xlsx" \
  --faq   "data/raw/FAQ (1).xlsx" \
  --out   "data/processed/kb.sqlite"

# 3) Check the KB is ready (DB/tables/retriever; LLM status is informational)
.venv/bin/python -m src.rag.router --readiness

# 4) Ask a question deterministically (no LLM needed for routing)
.venv/bin/python -m src.rag.router --query "Novorapid" --insurance-chip "بیمه تامین اجتماعی"

# 5) Or launch the Gradio demo (session continuity + sources/fallback)
.venv/bin/python -m src.app_demo --gradio
```

---

## How to start the LLM server

The bot can run fully deterministically (retrieval-only) with no LLM. If you
want the optional LLM rephrase/hint path, start a local OpenAI-compatible
server and point the bot at it.

**gpu_vllm (workstation / RTX):**
```bash
# install vLLM, then:
./scripts/run_llm.sh gpu_vllm          # serves :8000 (VLLM_BASE_URL default)
# or explicitly:
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000
export RUNTIME_PROFILE=gpu_vllm
```

**cpu_llamacpp (home laptop):**
```bash
# install llama.cpp and have a GGUF model, then:
./scripts/run_llm.sh cpu_llamacpp      # serves :8080 (LLAMACPP_BASE_URL default)
export RUNTIME_PROFILE=cpu_llamacpp
```

Override endpoints/models via env (see `.env.example`): `VLLM_BASE_URL`,
`VLLM_MODEL`, `LLAMACPP_BASE_URL`, `LLAMACPP_MODEL`. Set
`EXCLUDE_ARMED_FORCES=true` to exclude Armed Forces entries.

The LLM is used only for a bounded rephrase/hint — never to invent codes or
search strings. When the endpoint is offline, the router degrades to
deterministic retrieval and escalates/logs appropriately (no fabrication).

---

## How to run the bot

- CLI (one-shot): `.venv/bin/python -m src.rag.router --query "..." --insurance-chip "..."`
- Gradio demo: `.venv/bin/python -m src.app_demo --gradio` (or
  `./scripts/run_bot.sh --gpu --gradio`)
- Helper scripts: `./scripts/run_bot.sh --cpu|--gpu [--gradio|--query "..."]`

The Gradio UI has insurance chips (تامین اجتماعی / سلامت / نیروهای مسلح /
هردو بیمه / همه), shows route, confidence, sources/citations, degraded-fallback
status, and keeps a session id for continuity across turns.

---

## How to run the full eval suite

All eval suites are headless and use **temporary DB copies**; production
`data/processed/kb.sqlite` is never modified.

```bash
# 10-case regression + HITL + multi-turn (+ extended = all)
.venv/bin/python scripts/eval_rag_10.py --extended

# 36-case golden suite (items per insurance, FAQ intents, dialogues,
# compound, OOD/escalation, follow-up switching) + dedup
.venv/bin/python scripts/eval_golden.py

# unit/integration checks (LLM client, router, demo)
.venv/bin/python verify.py
```

Reports are written to `docs/` (e.g. `eval_report_day3.md`,
`eval_golden_report.md`).

---

## How to use the HITL approval CLI

```bash
# list pending questions (with slots, recent turns, confidence, reason)
.venv/bin/python scripts/hitl_approve.py --db data/processed/kb.sqlite list

# stage/see an answer for a pending row
.venv/bin/python scripts/hitl_approve.py --db data/processed/kb.sqlite answer 3

# approve: PII-strip, insert into faq_intent or items_catalog, mark resolved,
# trigger incremental re-index
.venv/bin/python scripts/hitl_approve.py --db data/processed/kb.sqlite approve 3 \
    --target items_catalog --answer "approved answer text ..."

# or from a file
.venv/bin/python scripts/hitl_approve.py --db data/processed/kb.sqlite approve 3 \
    --target faq_intent --file answer.txt
```

For safe experimentation, point `--db` at a copy (e.g. `/tmp/kb.sqlite`) —
production is not modified by tests. Approvals write to the KB on the target
DB; re-indexing rebuilds the retriever so the next identical query hits the KB.

---

## Docker (optional)

```bash
cp .env.example .env
# CPU profile (bot + optional llama.cpp server):
docker compose --profile cpu_llamacpp up bot
# GPU profile:
docker compose --profile gpu_vllm up bot
```

The bot image runs the Gradio demo by default. `scripts/run_llm.sh` (or the
`vllm`/`llamacpp` compose profiles) starts the LLM server; set `RUNTIME_PROFILE`
and the matching `*_BASE_URL` in `.env`. The LLM server images are external
(vLLM / a llama.cpp GGUF image) — pin/choose images suited to your hardware.

---

## Troubleshooting / readiness

- `python -m src.rag.router --readiness` reports DB/tables/retriever/LLM status
  (LLM offline is a warning, not a failure for deterministic routing).
- If FAQ hits look weak, you may be on the hash-embedding fallback (no
  sentence-transformers/torch). Install the optional embedding stack for
  `BAAI/bge-m3` embeddings, or rely on the deterministic KB path.
- Persian transliterations are aliased to Latin KB terms (e.g.
  `انسولین نوورپید → novorapid`); some English queries that map only to
  Persian KB text (e.g. bare `sonography`) may escalate — use the Persian
  term or the full intent phrasing.
