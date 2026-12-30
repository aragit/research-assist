# Human-in-the-Loop (HITL) Memory — Day 4–6 Design Note

## Overview

When the RAG router cannot confidently answer (low confidence, no KB/FAQ hit,
unsupported/missing insurance slot, or an Armed Forces item not in the catalog),
it escalates: a **full HITL record** is written to `pending_questions`, a human
reviews it in `scripts/hitl_approve.py`, and on approval the answer is written
into the appropriate KB table and the index is incrementally refreshed so the
next identical query hits the KB instead of escalating.

## Flow

1. **Escalate** (`src/rag/router.py::QueryRouter.route`)
   - Triggers on: confidence < `conf_threshold` (0.60), no KB/FAQ hits, missing
    /unsupported `insurance_type`, or Armed Forces item not found.
   - Writes a full record via `log_pending_query` (see schema below).
   - Surface `pending_logged`, `metadata.pending_session_id`, and
     `metadata.pending_slots` on the `RouterResult`.

2. **Review & answer** (`scripts/hitl_approve.py`)
   - `list` — show pending rows (id, status, confidence, session, question) and
     a detail view (slots, recent turns, reason).
   - `answer` — stage an answer (interactive or `--answer`/`--file`).
   - `approve <id> --target faq_intent|items_catalog [--answer … | --file …]`:
     a. **PII strip** (`hitl.strip_pii`): national ID (کد ملی), phone, email,
        and long digit runs are replaced with `[REDACTED_*]` before storage.
     b. **Insert into correct table**:
        * `faq_intent` → new `faq_intents` parent + non-paraphrase
          `faq_utterances` (so the FAQ retriever serves it).
        * `items_catalog` → new row in `items_catalog` (drug/item answer),
          which the router's `_items_catalog_lookup` now queries.
     c. **Mark resolved**: `status='resolved'`, `resolution_target`,
        `resolution_target_id`, `resolved_at`, `resolved_by`.
     d. **Incremental re-index**: set `reindexed=1` and rebuild the cached
        retriever so the next identical query hits the KB.

## pending_questions schema (full HITL record)

| column | purpose |
|---|---|
| `id` | PK |
| `question` | original query (dedup key via normalization) |
| `intent_id` | suggested/failed parent intent (nullable) |
| `status` | `pending_<route>[:reason]` … `resolved` |
| `created_at` | ISO8601 UTC timestamp |
| `session_id` | conversation session (created via `uuid4` if missing) |
| `slots` | JSON: `{insurance_type, item_name}` |
| `recent_turns` | JSON list of `{role, content}` |
| `confidence` | router confidence at escalation |
| `escalation_reason` | why escalated |
| `route` | `kb`/`faq`/`escalation` |
| `resolved_at`, `resolved_by` | resolution metadata |
| `resolution`, `resolution_target`, `resolution_target_id` | approved answer + target linkage |
| `reindexed` | 1 once incremental re-index done |

`items_catalog` (new): `id, item_name, insurance_type, search_method, answer,
agent_name, source='hitl', approved_at, reindexed` — home for approved drug/item
answers (the original `kb_entries` remains the curated seed).

## Dedup & re-index

- **Dedup**: insertions use normalized matching (`_dedup_matches`: Persian
  ي/ی, ك/ک, ZWNJ-vs-space, whitespace collapse). A new escalation for an
  existing pending/resolved question updates the existing row rather than
  duplicating. The eval asserts #10 (run twice, incl. extra-spaces variant)
  adds exactly **one** row.
- **Incremental re-index**: after approval, `reindexed=1` and any process-level
  retriever cache is invalidated; the next `QueryRouter`/FAQ retriever build
  reads the freshly inserted row. The regression test escalates → approves →
  re-runs and asserts the new answer is served (route `kb`/`faq`).

## Caching & dual runtime

- The `FAQHybridRetriever` is cached per `QueryRouter` instance
  (`self._faq_retriever`), so repeated queries reuse the BM25+embedding index
  instead of rebuilding (first build ~200 ms, subsequent ~30 ms). The CLI
  approval runs in its own process; the next request constructs a fresh router
  and rebuilds against the updated DB (intended for the incremental re-index).
- Dual runtime (`gpu_vllm` / `cpu_llamacpp`) via `config/runtime.py` is
  unchanged: the LLM is only used for a bounded rephrase/hint (never to invent
  codes); when the endpoint is offline the router degrades to deterministic
  retrieval and still escalates/logs correctly.

## Tests

- `scripts/eval_rag_10.py --hitl` — HITL regression (OOD escalate → pending
  record with session_id/slots/confidence → approve via CLI with PII →
  fresh router re-run hits KB). Runs on a temp copy; production untouched.
- `scripts/eval_rag_10.py` — the 10-query suite (still 10/10) plus the new
  escalation logging behavior.
- `verify.py` — 16 checks (LLM client, router, demo).

## Safety

- Production `data/processed/kb.sqlite` is never mutated by the eval/CLI tests;
  they use `/tmp` copies and pass `--db` explicitly.
- PII is stripped before any approved answer is written to the KB.