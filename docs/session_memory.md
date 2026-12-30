# Multi-Turn Session Memory & Edge Cases — Days 7–10 Design Note

## Overview

The router now carries lightweight conversation state keyed by `session_id`
(auto-minted on first call, reused by the caller on subsequent turns). On each
request the router:

1. loads the session (or creates it),
2. inherits the session's `insurance_type` when the current message does not
   name one,
3. resolves follow-up patterns ("same for X", "for تامین", "also check my
   login/password/SIAM") and compound queries (item + operational in one
   message),
4. runs the (possibly split) retrieval,
5. saves the assistant reply + updated slots back to the session.

When escalating, the **full recent turns + current slots** are attached to the
`pending_questions` record so the approval CLI (`scripts/hitl_approve.py`)
shows complete context.

## Components

### `src/rag/sessions.py` — session store
SQLite table `sessions` (created on demand; production seed does not include it):

| column | purpose |
|---|---|
| `session_id` | PK |
| `turns` | JSON list of `{role, content}`, kept to the last `MAX_TURNS=10` |
| `slots` | JSON dict: `insurance_type`, `item_name`, `last_route`, `last_confidence`, extras |
| `last_route`, `last_confidence` | denormalized for quick reads |
| `turn_count`, `created_at`, `updated_at` | bookkeeping |

Helpers: `load_session` (create-or-load), `save_turn` (append user+assistant
turns, merge slots, update last_route/confidence/updated_at), `get_turns`,
`get_slots`, `new_session_id`.

### `src/rag/followups.py` — pattern resolution
`resolve_followup(query, session_slots, prior_topic)` returns a `FollowUpPlan`:
- `insurance_override` — when the message switches insurance
  ("same for سلامت", "for تامین", "برای ...").
- `carry_over_topic` — "same/همین/پس" references the prior item.
- `operational` — login/password/SIAM/register/reset keywords.
- `compound` — item request AND operational question together.
- `additional_query` — the extra sub-query for compound handling.

`query_variants(query)` / `expand_query_aliases(query)` handle Persian
transliteration: e.g. "انسولین نوورپید" → appends the Latin KB keyword
"novorapid" (and `query_variants` also tries the alias-only form) so the
deterministic KB lookup matches KB entries that store the Latin brand. This is
an alias to existing KB keywords — no codes or search strings are invented.

`split_compound(query)` splits a compound message into item/op parts.

### `src/rag/router.py` — integration
- `route(..., session_id=...)` (or `context["session_id"]`) loads the session,
  inherits insurance when unnamed, resolves follow-ups, handles compound queries
  via `_compose_compound` (runs item + operational sub-queries and merges:
  answers the answerable part(s), escalates with combined context when a part
  is unanswerable).
- `_run_single` tries KB then FAQ over `query_variants` (original +
  alias-expanded + alias-only), stopping early on the original if it hits (fast
  path ~10–20 ms).
- Session save (`save_turn`) happens when the caller is in a multi-turn session
  (`session_id` provided) **or** the result escalates (so HITL records carry
  context). Standalone single-shot queries skip the write on the fast path.
- Escalation always passes the effective context (minted session id + recent
  turns) to `_maybe_log_pending`, so `pending_questions` gets complete
  `recent_turns` + `slots`.

## Follow-up patterns supported
- "same for سلامت" / "for تامین" / "برای سلامت چی؟" → switch insurance (and
  carry the prior topic when referenced).
- "also check my login / password / SIAM" (or Persian "رمز عبور", "سین",
  "ثبت نام") → operational sub-intent; if combined with an item request, the
  router answers both (merging `[item]` + `[operational]` answers) and escalates
  any part that cannot be answered.

## Escalation enrichment (requirement 3)
`_maybe_log_pending` builds `slots = hitl.extract_slots(query, result.insurance_type)`
(so the inherited/session insurance is captured) and passes the full
`recent_turns` from the effective context. The approval CLI's `list`/`answer`
display these. Verified: an escalation mid-session stores N turns (> prior) and
the inherited `insurance_type` in `slots`.

## Tests (`scripts/eval_rag_10.py`)
- `--multiturn` (12 checks): the 3-turn scenario (T1 novorapid/تامین → T2
  "برای سلامت چی؟" switches → T3 password FAQ inherits سلامت), session
  persistence (6 turns, slots), compound dual-answering, and an OOD follow-up
  escalation that attaches recent turns + inherited slots.
- `--hitl` (10 checks): OOD → pending → approve (PII-strip) → fresh router
  re-run hits KB.
- Default 10-query suite (10/10) unchanged.

All tests run on `/tmp` copies; production `data/processed/kb.sqlite` is not
mutated by the eval.

## Safety / invariants preserved
- Dual runtime (`gpu_vllm` / `cpu_llamacpp`) intact; LLM used only for a
  bounded hint, never to invent codes.
- No code/search-string invention; alias expansion only maps existing KB terms.
- FAQ retriever cached per router instance.
- `hitl_approve.py` PII stripping and approve→insert→resolve→reindex intact.