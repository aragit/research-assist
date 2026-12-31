#!/usr/bin/env python3
"""Doctor-query routing for the Medario QA bot.

Routes a user query to one of:

* ``kb_lookup``       - deterministic SQL + RapidFuzzy lookup over
  ``kb_entries``/``glossary_terms`` filtered by the ``insurance_type`` slot.
* ``faq``             - ``FAQHybridRetriever`` (BM25 + embeddings) returning
  the parent ``answer_text`` plus a confidence score.
* ``escalation``      - a candidate for human review when confidence is below
  a threshold, or the ``insurance_type`` slot is unsupported/missing.

Safety invariants enforced here:

* The LLM is never allowed to invent drug codes or search strings.  When the
  LLM is unavailable/offline (``degraded``) we fall back to the deterministic
  retrieval results (or escalate); we do NOT let free-form model text become
  the answer.
* Source citations are preserved from the retrieval hits (utterance id,
  kb entry id, agent name, method).
* ``degraded_fallback`` metadata is surfaced on every result.
* Low-confidence / unmatched queries are logged into ``pending_questions``
  without duplicating rows that already exist for the same normalized query.
"""

from __future__ import annotations

import json
import os
import sqlite3
import re
import uuid
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.rag.retriever import (
    KBHit,
    FAQHit,
    FAQHybridRetriever,
    _fuzzy_matches,
    _fuzzy_score,
    _tokens,
    kb_lookup,
)
from src.rag import sessions as _sessions
from src.rag import followups as _followups


# --------------------------------------------------------------------------- #
# Insurance-type handling
# --------------------------------------------------------------------------- #

# Canonical insurance chips -> accepted raw values (Persian + aliases)
INSURANCE_CHIPS = {
    "تامین اجتماعی": "بیمه تامین اجتماعی",
    "سلامت": "بیمه سلامت",
    "نیروهای مسلح": "نیروهای مسلح",
    "هردو بیمه": "هردو بیمه",  # dual-coverage rows (literal filter)
    "همه": None,  # wildcard: no insurance_type filter
}

# Aliases users/typeahead may send that map to a canonical chip value.
INSURANCE_ALIASES = {
    "تامین": "بیمه تامین اجتماعی",
    "تامین اجتماعی": "بیمه تامین اجتماعی",
    "social security": "بیمه تامین اجتماعی",
    "tamin": "بیمه تامین اجتماعی",
    "سلامت": "بیمه سلامت",
    "سلامت بیمه": "بیمه سلامت",
    "health": "بیمه سلامت",
    "salamat": "بیمه سلامت",
    "مسلح": "نیروهای مسلح",
    "نیروی مسلح": "نیروهای مسلح",
    "military": "نیروهای مسلح",
    "armed forces": "نیروهای مسلح",
    "هردو بیمه": "هردو بیمه",
    "both": "هردو بیمه",
    "dual": "هردو بیمه",
    "all": None,
    "همه": None,
}


def normalize_insurance_slot(raw: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Map a raw insurance selector to a canonical value (or None for wildcard).

    Returns ``(canonical_value, error)``.  ``canonical_value`` is None when the
    slot is "همه"/wildcard or unsupported; ``error`` is set when the slot is
    explicitly provided but unsupported.
    """
    if raw is None:
        return None, None
    s = str(raw).strip()
    if not s:
        return None, "missing insurance_type"
    # Direct match to a chip label or canonical value
    for label, canonical in INSURANCE_CHIPS.items():
        if s == label or s == (canonical or ""):
            return canonical, None
    # Alias match
    low = s.lower()
    for alias, canonical in INSURANCE_ALIASES.items():
        if low == alias.lower():
            return canonical, None
    # Substring heuristics (be conservative: only exact-ish matches)
    if "تامین" in s and "سلامت" not in s:
        return "بیمه تامین اجتماعی", None
    if "سلامت" in s and "تامین" not in s:
        return "بیمه سلامت", None
    if "مسلح" in s or "لحح" in s or "nirui" in low.lower():
        return "نیروهای مسلح", None
    # Unknown
    return None, f"unsupported insurance_type: {s!r}"


def resolve_insurance_for_query(
    query_insurance: Optional[str],
    chip: Optional[str],
    *,
    insurance_provided: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve the effective insurance filter, preferring the explicit slot.

    ``chip`` is the UI chip (one of INSURANCE_CHIPS keys or None).  Returns
    ``(canonical_or_wildcard, error)``.  When no insurance context is
    provided at all (``insurance_provided`` False and no chip/query string) we
    return a "missing insurance_type" error so the router escalates instead of
    silently assuming "همه".
    """
    if not insurance_provided and chip is None and not query_insurance:
        return None, "missing insurance_type (provide a chip or 'همه')"
    if chip is not None:
        # chip is a label key in INSURANCE_CHIPS
        if chip in INSURANCE_CHIPS:
            return INSURANCE_CHIPS[chip], None
        # If a raw canonical was passed as chip
        canon, err = normalize_insurance_slot(chip)
        return canon, err
    return normalize_insurance_slot(query_insurance)


# --------------------------------------------------------------------------- #
# Normalization helpers for dedup logging
# --------------------------------------------------------------------------- #

_ZWNJ = "\u200c"
_AR_YEH = "ي"
_FA_YEH = "ی"
_AR_KAF = "ك"
_FA_KAF = "ک"


def _norm_for_dedup(text: str) -> str:
    """Normalize text for duplicate detection (Persian chars + whitespace).

    Removes ZWNJ and Arabic yeh/kaf variants, lowercases, and collapses
    whitespace so that 'رمز عبور' (space) and 'رمز\u200cعبور' (ZWNJ) dedupe
    together.
    """
    if not text:
        return ""
    t = str(text)
    t = t.replace(_ZWNJ, "").replace(_AR_YEH, _FA_YEH).replace(_AR_KAF, _FA_KAF)
    t = t.lower()
    # Collapse all whitespace runs (including the gap left by removed ZWNJ)
    t = re.sub(r"\s+", " ", t).strip()
    # Also treat no-space-after-ZWNJ vs space as equivalent by removing
    # single spaces between Persian letters is too aggressive; instead we
    # additionally build a space-stripped variant for comparison below.
    return t


def _dedup_keys(text: str) -> set:
    """Return a set of dedup keys for a query (normalized variants).

    We consider multiple normalized forms equivalent so that ZWNJ-vs-space,
    Arabic-yeh/Farsi-yeh, and Arabic-kaf/Farsi-kaf differences all dedupe.
    """
    if not text:
        return set()
    t = str(text)
    t = t.replace(_ZWNJ, "").replace(_AR_YEH, _FA_YEH).replace(_AR_KAF, _FA_KAF)
    t = t.lower()
    collapsed = re.sub(r"\s+", " ", t).strip()
    no_space = re.sub(r"\s+", "", collapsed)
    return {collapsed, no_space}


def _dedup_matches(a: str, b: str) -> bool:
    """True if two queries dedupe together (any normalized form overlaps)."""
    return bool(_dedup_keys(a) & _dedup_keys(b))


# --------------------------------------------------------------------------- #
# Retrieval result
# --------------------------------------------------------------------------- #

@dataclass
class RouterResult:
    """Outcome of routing a doctor query.

    Attributes
    ----------
    route:
        One of ``kb``, ``faq``, or ``escalation``.
    answer_text:
        The best answer found (empty when escalating).
    sources:
        List of citation dicts (utterance_id / kb id / agent_name / method).
    confidence:
        Combined confidence score in [0, 1] (0 when escalating).
    insurance_type:
        The canonical insurance filter actually used (None = wildcard).
    insurance_error:
        Set when the slot was unsupported/missing (triggers escalation).
    degraded_fallback:
        True when the LLM was offline/unusable and we used retrieval or a
        safe fallback instead of a model answer.
    degraded_reason:
        Human-readable reason when degraded_fallback is True.
    llm_invoked:
        Whether an LLM call was attempted.
    escalation_reason:
        Why escalation was chosen (empty otherwise).
    pending_logged:
        True if this query was logged into pending_questions.
    """

    route: str
    answer_text: str = ""
    sources: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    insurance_type: Optional[str] = None
    insurance_error: Optional[str] = None
    degraded_fallback: bool = False
    degraded_reason: str = ""
    # Phase 2: Path A two-band observability (kb route) and cross-insurance mismatch.
    kb_band: str = ""  # "authoritative" | "ambiguous" | "ambiguous_mismatch" | "alias_only" | "none"
    cross_insurance_mismatch: bool = False
    # Phase 3: compound sub-query confidences + min() gate (see _compose_compound).
    sub_query_confidences: Dict[str, float] = field(default_factory=dict)
    min_sub_confidence: float = 0.0
    sub_confidence_gate: bool = False  # True when min(sub) forced escalation
    # Cross-insurance mismatch warning text surfaced to the caller/UI (Phase 3).
    insurance_mismatch_warning: str = ""
    llm_invoked: bool = False
    escalation_reason: str = ""
    pending_logged: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Pending-question logging (dedup)
# --------------------------------------------------------------------------- #

def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Ensure pending_questions (full HITL schema) and items_catalog exist."""
    from src.rag import hitl  # local import to avoid cycles

    hitl.ensure_schema(conn)


def _extract_session_id(context: Optional[Dict[str, Any]]) -> str:
    """Return a session id from context, or create one if missing."""
    if context:
        sid = context.get("session_id")
        if sid:
            return str(sid)
    # Create (and remember) a session id for this process/conversation.
    sid = getattr(_ensure_schema, "_session_id", None)
    if not sid:
        sid = uuid.uuid4().hex
        _ensure_schema._session_id = sid
    return sid


def log_pending_query(
    db_path: str,
    question: str,
    intent_id: Optional[int] = None,
    *,
    route: str = "escalation",
    confidence: float = 0.0,
    reason: str = "",
    session_id: Optional[str] = None,
    slots: Optional[Dict[str, Optional[str]]] = None,
    recent_turns: Optional[List[Dict[str, str]]] = None,
) -> bool:
    """Log a low-confidence/unmatched query into pending_questions as a full
    HITL record.

    Writes: original query, session_id (created if missing), extracted slots
    (insurance_type, item_name), recent conversation turns, timestamp,
    confidence, and reason for escalation.  Deduplicates on the normalized
    question (never duplicates an existing pending or resolved row).

    Returns True if a new row was inserted, False if it already existed.
    """
    if not question or not str(question).strip():
        return False
    conn = sqlite3.connect(db_path)
    try:
        _ensure_schema(conn)
        cur = conn.cursor()
        # Dedup: same normalized question already present (pending or resolved)
        # -> do not duplicate.
        cur.execute("SELECT id, question, status FROM pending_questions")
        for row_id, qtext, status in cur.fetchall():
            if _dedup_matches(qtext or "", question):
                # Update metadata on the existing row (keep single source of
                # truth) if we have richer context, but do not duplicate.
                if session_id or slots or recent_turns:
                    cur.execute(
                        "UPDATE pending_questions SET session_id=COALESCE(?, session_id), "
                        "slots=COALESCE(?, slots), recent_turns=COALESCE(?, recent_turns), "
                        "confidence=MAX(confidence, ?) WHERE id=?",
                        (
                            session_id,
                            json.dumps(slots, ensure_ascii=False) if slots else None,
                            json.dumps(recent_turns, ensure_ascii=False) if recent_turns else None,
                            float(confidence),
                            row_id,
                        ),
                    )
                    conn.commit()
                return False

        sid = session_id or _extract_session_id({})
        slots_json = json.dumps(slots or {}, ensure_ascii=False)
        turns_json = json.dumps(recent_turns or [], ensure_ascii=False)
        status = f"pending_{route}" + (f":{reason}" if reason else "")
        cur.execute(
            """INSERT INTO pending_questions
                (question, intent_id, status, session_id, slots, recent_turns,
                 confidence, escalation_reason, route, created_at,
                 resolved_at, resolved_by, resolution, resolution_target,
                 resolution_target_id, reindexed)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, 0)""",
            (
                question,
                intent_id,
                status,
                sid,
                slots_json,
                turns_json,
                float(confidence),
                reason,
                route,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        return True
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #

DEFAULT_CONF_THRESHOLD = 0.60
DEFAULT_KB_FUZZY_THRESHOLD = 75
DEFAULT_FAQ_TOP_K = 3
# Strict FAQ: require the top hit to beat the next distinct original/expanded
# candidate by this margin (or be very confident) to avoid ambiguous answers.
DEFAULT_FAQ_MARGIN = 0.20
DEFAULT_FAQ_HIGH_CONF = 0.88
# A covering hit at or above this confidence is accepted even if the margin
# over the next candidate is small (coverage strongly indicates the right intent).
DEFAULT_FAQ_MARGIN_ACCEPT = 0.66


# Generic intent/filler words that carry no identifying meaning (for strict
# KB answer policy: an alias_only hit is safe only if the query's non-generic
# tokens are all explained by it).
_GENERIC_INTENT_WORDS = {
    "چطور", "چی", "چیست", "چقدر", "قیمت", "به", "را", "در", "بار", "برای",
    "کنم", "کن", "تایپ", "تایپکنم", "نماید", "است", "اجازه", "دارم",
    "داریم", "میخوام", "میخواهم", "لطفا", "میشه", "ممکنه", "سؤال", "سوال",
    "info", "how", "what", "price", "much", "the", "is", "are", "to",
    "type", "please", "show", "get", "find",
    # Persian quantity/price/intent fillers
    "چنده", "چند", "قیمت", "بها", "بهاي", "هزار", "تومان", "میه", "می‌دهم",
    "وجود", "داره", "داریم", "ی", "لازم", "رمز", "نام", "کد",
# common verb/negation/grammatical forms (low information, shouldn't block)
    "کار", "کارها", "نمیکنه", "نمی", "نمیشه", "میکنه", "میشه",
    "هست", "بود", "باشه", "شده", "نیست", "نداره", "ان", "یا", "که",
    "معنیش", "معنی", "چیه", "چی است", "چیستان", "معنی میده", "شده",
}


# Common Persian/English function/verb/particle words that may remain
# uncovered when a hit represents the query's subject (low-information words).
# If an uncovered token is NOT in this set, the hit is rejected as not
# representing the query (avoids wrong-domain matches like an eGFR lab entry
# for an "app prescription" query that lacks "اپ").
_FUNCTION_WORDS = {
    "رو", "را", "به", "در", "از", "برای", "با", "و", "یا", "که", "چی",
    "چیه", "چطور", "چگونه", "کنم", "کنید", "کن", "ثبت", "ثبتکنم", "ثبت کنید",
    "میشه", "ممکنه", "لازم", "هست", "بود", "باشه", "نیست", "نداره",
    "داره", "دارم", "داریم", "میخوام", "میخواهم", "لطفا",
    "نمیکنه", "نمی", "نمیشه", "میکنه", "کرد", "کردم", "کرده", "کردن",
    "این", "آن", "اون", "اینا", "هارا", "میشود", "میگردد", "طبق", "زیر",
    "روی", "برو", "بین", "تا", "کاغذ", "موضوع", "درباره", "راجع",
}

# FAQ action/verb words and stems: these describe the requested action ("how
# do I get/ send the code") rather than the subject, so they should not block
# a correct intent match.  Kept separate from _FUNCTION_WORDS so KB strictness
# is unchanged.
_FAQ_ACTION_WORDS = {
    "بگیرم", "بگیر", "بگیرید", "بگیری", "بگیریم", "بگیرند", "دستمگیر",
    "بدم", "بفرست", "بفرستم", "بفرستید", "فرست", "ارسال", "ارسالم", "مهیا",
    "زنم", "زن", "ثبت", "ثبتم", "کار", "کدم", "داشتم", "دارم", "هست",
    "لازم", "میخوام", "میکه", "میشه", "میشه", "چطور", "چگونه", "چجوری",
    "راه", "طور", "طریق", "روش", "کی", "کِی", "وقتی",
}
_FAQ_ACTION_STEMS = {
    "بگیر", "بفرست", "فرست", "ارسال", "ثبت", "زن", "فرست", "گیر", "دست",
}


# Question adverbs that describe the ask ("where/why/how much") rather than
# the subject; tolerated in FAQ coverage so e.g. "کجا بگیرم" doesn't block a
# correct tracking/intent match.  Kept separate from _FUNCTION_WORDS so the
# strict KB policy is unchanged.
_FAQ_QUESTION_WORDS = {
    "کجا", "کجاست", "چرا", "چقدر", "چند", "کدام", "چه", "چهکار",
    "چهجا", "وقتی", "کِی", "چهسری", "چندتا",
}


def _query_has_tracking_intent(query: str) -> bool:
    """True when the query explicitly asks about a prescription tracking /
    re-feed code ("کد پیگیری/رهگیری/ارسال نسخه")."""
    q = (query or "").lower()
    if not any(k in q for k in ("پیگیری", "رهگیری", "tracking", "track")):
        return False
    # Require a prescription/code context so we don't hijack unrelated
    # "پیگیری" uses (e.g. "پیگیری شکایت").
    return any(k in q for k in ("کد", "نسخه", "دارو", "معاینه", "test", "prescription"))


def _extract_item_topic(src: Any) -> Optional[str]:
    """Return a clean item term for a KB/FAQ hit, used as the session topic.

    Prefers a Latin keyword from the known aliases (e.g. "novorapid") that
    appears in the hit's text, so a follow-up like "برای سلامت چی؟" can carry
    the item across insurance without dragging in boilerplate search text.
    Falls back to the FAQ intent_question / KB search_method / answer text.
    """
    try:
        from src.rag.followups import TERM_ALIASES
        form_to_latin: Dict[str, str] = {}
        for latin, forms in TERM_ALIASES.items():
            for f in [latin] + list(forms):
                form_to_latin[f.lower()] = latin
        fields = [src.get("intent_question"), src.get("search_method"),
                  src.get("rahnama"), src.get("answer_text")]
        # If this is a FAQ hit, the full intent_question carries the specific
        # context (e.g. "بیمه سلامت ... رمز عبور"); prefer it over a generic
        # Latin keyword so a vague follow-up re-matches the same intent.
        if src.get("intent_id") and src.get("intent_question"):
            return str(src["intent_question"])[:200]
        for f in fields:
            if not f:
                continue
            fl = str(f).lower()
            for term, latin in form_to_latin.items():
                if len(term) >= 4 and term in fl:
                    return latin
    except Exception:
        pass
    return None


def _coverage_specificity(query: str, text: str) -> float:
    """0-100 stem-prefix specificity boost for ``text`` vs ``query``.

    Local equivalent of the removed ``_specificity_score`` (Phase 2 task 5):
    used by KB/FAQ coverage so removing the retriever helper did not break
    coverage.  Rewards candidates sharing the query's distinctive tokens via
    stem-prefix matching (کمر matches کمری); 0 when no meaningful overlap.
    """
    from src.rag.retriever import _SPECIFIC_STOP, _stem_prefix, _tokens

    if not query or not text:
        return 0.0
    qt_raw = _tokens(query)
    tt_raw = _tokens(text)
    if not qt_raw or not tt_raw:
        return 0.0
    q_stems = {_stem_prefix(t) for t in qt_raw if _stem_prefix(t) not in _SPECIFIC_STOP and t not in _SPECIFIC_STOP}
    if not q_stems:
        return 0.0
    t_stems = {_stem_prefix(t) for t in tt_raw}
    overlap = set()
    for qs in q_stems:
        if qs in t_stems:
            overlap.add(qs)
        else:
            for ts in t_stems:
                if len(qs) >= 3 and len(ts) >= 3 and (qs.startswith(ts) or ts.startswith(qs)):
                    overlap.add(qs)
                    break
    if not overlap:
        return 0.0
    coverage = len(overlap) / len(q_stems)
    return round(min(100.0, coverage * 100.0 * min(1.0, len(overlap) / 1.5 + 0.3)), 1)


class QueryRouter:
    """Routes doctor queries to KB lookup, FAQ retrieval, or escalation."""

    def __init__(
        self,
        db_path: str,
        *,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        kb_fuzzy_threshold: int = DEFAULT_KB_FUZZY_THRESHOLD,
        faq_top_k: int = DEFAULT_FAQ_TOP_K,
        faq_margin: float = DEFAULT_FAQ_MARGIN,
        faq_high_conf: float = DEFAULT_FAQ_HIGH_CONF,
        faq_margin_accept: float = DEFAULT_FAQ_MARGIN_ACCEPT,
        thresholds: Optional[Any] = None,
        llm_client: Any = None,
        llm_config: Any = None,
        log_pending: bool = True,
        allow_llm_by_default: bool = True,
        min_sub_confidence: Optional[float] = None,
        decision_logger: Any = None,
        runtime_config: Any = None,
        rephrase_enabled: Optional[bool] = None,
        validate_answers: Optional[bool] = None,
    ):
        self.db_path = db_path
        self.conf_threshold = conf_threshold
        # Phase 3: min(sub-query) gate for compound queries.  When None, uses
        # conf_threshold; set lower to allow a weaker sibling (still gated).
        self.min_sub_confidence = (
            conf_threshold if min_sub_confidence is None else float(min_sub_confidence)
        )
        # Phase 3 task 4: structured decision logger (optional).
        self._decision_logger = decision_logger
        # Phase 4: runtime profile / rephrase gating.  When a RuntimeConfig is
        # supplied (or loadable) the LLM rephrase is gated behind
        # cfg.rephrase_enabled and bounded by cfg.llm_rephrase_timeout_ms.
        # Deterministic templates remain authoritative for codes/search steps.
        self._runtime_config = runtime_config
        if self._runtime_config is None:
            try:
                from config.runtime import load_runtime_config

                self._runtime_config = load_runtime_config()
            except Exception:  # pragma: no cover
                self._runtime_config = None
        # Explicit per-constructor overrides win over the profile defaults.
        self.rephrase_enabled = (
            bool(getattr(self._runtime_config, "rephrase_enabled", False))
            if rephrase_enabled is None
            else bool(rephrase_enabled)
        )
        self.validate_answers = (
            bool(getattr(self._runtime_config, "validate_answers", True))
            if validate_answers is None
            else bool(validate_answers)
        )
        self.kb_fuzzy_threshold = kb_fuzzy_threshold
        self.faq_top_k = faq_top_k
        self.faq_margin = faq_margin
        self.faq_high_conf = faq_high_conf
        self.faq_margin_accept = faq_margin_accept
        self.log_pending = log_pending
        self.allow_llm_by_default = allow_llm_by_default
        # Phase 2: YAML thresholds with per-retrieval_mode slots.  When provided
        # (or loadable), they override the constructor defaults for the matching
        # mode; the constructor params remain as explicit overrides.
        if thresholds is None:
            try:
                from config.thresholds import load_thresholds

                thresholds = load_thresholds()
            except Exception:
                thresholds = None
        self.thresholds = thresholds
        # Phase 2: glossary_terms EN<->FA synonyms (lazy-loaded).
        self._glossary_synonyms: Optional[List[Tuple[str, str]]] = None

        # LLM: optionally inject a client/config.  By default we use the
        # OpenAI-compatible client from src.llm.client backed by
        # config.runtime (gpu_vllm / cpu_llamacpp).  When the endpoint is
        # offline the LLM degrades and we fall back to deterministic retrieval
        # without inventing codes.
        self._llm = llm_client
        self._llm_config = llm_config
        if self._llm_config is None:
            try:
                from config.runtime import load_runtime_config

                self._llm_config = load_runtime_config()
            except Exception:  # pragma: no cover - config should always load
                self._llm_config = None

        # Lazy FAQ retriever instance (built on first FAQ use).
        self._faq_retriever: Optional[FAQHybridRetriever] = None

    # ------------------------------------------------------------------ #
    def _get_faq_retriever(self) -> Optional[FAQHybridRetriever]:
        if self._faq_retriever is None:
            try:
                self._faq_retriever = FAQHybridRetriever(self.db_path)
            except Exception:
                self._faq_retriever = None
        return self._faq_retriever

    # ------------------------------------------------------------------ #
    def _items_catalog_lookup(
        self,
        query: str,
        insurance_type: Optional[str],
        fuzzy_threshold: int,
        max_results: int,
    ) -> List[KBHit]:
        """Search the approved items_catalog (HITL-approved drug/item answers).

        Returns KBHit-like entries (id=None, source='items_catalog') so the
        router can serve approved answers that were not in the original KB.
        """
        if not os.path.exists(self.db_path):
            return []
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            # Ensure table exists (no-op if present).
            cur.execute(
                "CREATE TABLE IF NOT EXISTS items_catalog ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "item_name TEXT NOT NULL, insurance_type TEXT, "
                "search_method TEXT, answer TEXT, agent_name TEXT, "
                "source TEXT DEFAULT 'hitl', approved_at TEXT, reindexed INTEGER DEFAULT 0)"
            )
            if insurance_type:
                cur.execute(
                    "SELECT * FROM items_catalog "
                    "WHERE insurance_type = ? OR insurance_type IS NULL OR insurance_type = 'همه'",
                    (insurance_type,),
                )
            else:
                cur.execute("SELECT * FROM items_catalog")
            rows = cur.fetchall()
            conn.close()
        except Exception:
            return []

        hits: List[KBHit] = []
        for r in rows:
            # score against item_name / search_method / answer
            best = 0.0
            for field in ("item_name", "search_method", "answer"):
                val = r[field]
                if val and _fuzzy_matches(str(val), query, fuzzy_threshold):
                    best = max(best, _fuzzy_score(str(val), query))
            if best >= fuzzy_threshold:
                hits.append(
                    KBHit(
                        query=query,
                        insurance_type=r["insurance_type"],
                        search_method=r["search_method"] or r["item_name"],
                        codes=None,
                        rahnama=r["answer"],
                        glossary_matches=[],
                        fuzzy_score=best,
                        id=r["id"],
                    )
                )
        hits.sort(key=lambda h: h.fuzzy_score, reverse=True)
        return hits[:max_results]

    def _kb_route(
        self,
        query: str,
        insurance_type: Optional[str],
    ) -> List[KBHit]:
        """Deterministic KB lookup with STRICT provenance tracking.

        Variants: [original, expanded(aliases appended), alias_only(broad)].
        We annotate each hit with the variant it came from.  For ANSWERING we
        prefer a confident hit from the original or expanded variant; a broad
        alias_only hit alone is NOT sufficient to answer when the original query
        had specific terms and produced no confident match (that would be a
        "closest guess").  Returns hits sorted with original/expanded first.
        """
        variants = _followups.query_variants(query)
        # variant index -> provenance label
        prov = ["original"]
        if len(variants) > 1:
            prov.append("expanded")
        if len(variants) > 2:
            prov.append("alias_only")

        best_hits: List[KBHit] = []
        seen_ids = set()
        # Phase 2 (task 1): KB lookup fetches at the normal threshold; the
        # two-band classification (T_low/T_high) happens in _strict_best_kb
        # via _kb_band so authoritative hits answer directly and ambiguous hits
        # are only accepted when fully covering with no insurance mismatch.
        for idx, v in enumerate(variants):
            label = prov[idx] if idx < len(prov) else "original"
            kb_hits = kb_lookup(
                self.db_path,
                v,
                insurance_type=insurance_type,
                fuzzy_threshold=self.kb_fuzzy_threshold,
                max_results=self.faq_top_k,
            )
            catalog_hits = self._items_catalog_lookup(
                v,
                insurance_type,
                self.kb_fuzzy_threshold,
                self.faq_top_k,
            )
            for h in kb_hits + catalog_hits:
                if h.id not in seen_ids:
                    seen_ids.add(h.id)
                    h.variant = label
                    best_hits.append(h)
            # Fast path only if the ORIGINAL variant already yielded confident
            # hits; otherwise continue to expanded/alias_only to recall, but we
            # will enforce strict answering downstream.
            if idx == 0 and best_hits:
                # Original had hits; still collect expanded to catch better
                # disambiguated matches? Keep it simple: trust original hits
                # but continue once if expanded could improve - here we break
                # only when original produced a hit above threshold.
                if any(h.fuzzy_score / 100.0 >= self.conf_threshold for h in best_hits if h.variant == "original"):
                    break

        # Sort: original/expanded first (prio 0), then alias_only (prio 1);
        # within a tier, higher score first.
        def sort_key(h: KBHit):
            prio = 0 if h.variant in ("original", "expanded") else 1
            return (prio, -h.fuzzy_score)

        best_hits.sort(key=sort_key)
        # Deduplicate by id preserving order
        deduped: List[KBHit] = []
        seen = set()
        for h in best_hits:
            if h.id not in seen:
                seen.add(h.id)
                deduped.append(h)
        return deduped[: self.faq_top_k]

    def _get_glossary_synonyms(self) -> List[Tuple[str, str]]:
        if self._glossary_synonyms is None:
            try:
                from src.rag.followups import load_glossary_synonyms

                self._glossary_synonyms = load_glossary_synonyms(self.db_path)
            except Exception:
                self._glossary_synonyms = []
        return self._glossary_synonyms

    def _faq_route(self, query: str) -> List[FAQHit]:
        retriever = self._get_faq_retriever()
        if retriever is None:
            return []
        # Phase 2: Path B hybrid (BM25 + sqlite-vec dense, RRF, gated reranker)
        # when the resolved mode wants it and dense is usable.  The hybrid path
        # returns hits with method/degraded provenance; the strict selector below
        # still enforces the coverage/threshold policy.
        want_tracking = _query_has_tracking_intent(query)
        # Decide whether to prefer hybrid: if thresholds say hybrid_reranked or
        # dense_bm25 AND the retriever can build a dense index.
        mode_name = "dense_bm25"
        try:
            if self.thresholds is not None:
                # If a reranker is enabled for hybrid_reranked and dense exists,
                # prefer hybrid; otherwise BM25-only degraded is fine.
                mode_name = "hybrid_reranked"
        except Exception:
            mode_name = "dense_bm25"
        use_hybrid = False
        try:
            # Path B hybrid (BM25 + sqlite-vec dense, RRF) is the Phase 2 default
            # for FAQ retrieval.  search_hybrid degrades gracefully to bm25_only
            # when no dense runtime/model is present, so we can attempt it always
            # and fall back to the BM25 path if it yields nothing.
            if mode_name in ("hybrid_reranked", "dense_bm25"):
                use_hybrid = True
        except Exception:
            use_hybrid = False

        if use_hybrid:
            try:
                rerank_enabled = False
                rerank_top_n = 10
                if self.thresholds is not None:
                    md = self.thresholds.for_mode("hybrid_reranked")
                    rerank_enabled = md.rerank.enabled
                    rerank_top_n = md.rerank.top_n
                hits = retriever.search_hybrid(
                    query,
                    top_k=max(self.faq_top_k * 2, self.faq_top_k + 6),
                    include_paraphrases=True,
                    rerank_enabled=rerank_enabled,
                    reranker_top_n=rerank_top_n,
                )
                if hits:
                    # annotate variant/prov for the strict selector
                    for h in hits:
                        h.variant = "expanded"
                    return hits
            except Exception:
                pass  # fall through to BM25 path below
        # Try variants with provenance; prefer original/expanded for answering.
        try:
            variants = _followups.query_variants(
                query, self._get_glossary_synonyms()
            )
        except TypeError:
            # Older followups without glossary support.
            variants = _followups.query_variants(query)
        prov = ["original"]
        if len(variants) > 1:
            prov.append("expanded")
        if len(variants) > 2:
            prov.append("alias_only")
        best: List[FAQHit] = []
        seen_intent = set()
        # Tracking-intent queries ("کد پیگیری/رهگیری نسخه") need a WIDER
        # candidate pool so the tracking paraphrases ("کد رهگیری نسخه ...",
        # "پیامک کد پیگیری ...") reach the strict selector.  Those sit below
        # off-topic hits (e.g. SIAM) in plain BM25, so the default top_k would
        # drop them and pick the wrong intent.  We widen ONLY here - never the
        # confidence threshold, the margin, or the candidate set for any other
        # query - and the tracker below still requires full coverage.
        want_tracking = _query_has_tracking_intent(query)
        if want_tracking:
            pool_k = max(self.faq_top_k * 4, self.faq_top_k + 6)
        else:
            pool_k = self.faq_top_k
        for idx, v in enumerate(variants):
            label = prov[idx] if idx < len(prov) else "original"
            try:
                hits = retriever.search(v, top_k=pool_k)
            except Exception:
                hits = []
            for h in hits:
                h.variant = label
                key = (h.intent_id, h.is_paraphrase)
                if key not in seen_intent:
                    seen_intent.add(key)
                    best.append(h)
        # Sort: original/expanded FIRST (prio 0), then alias_only (prio 1);
        # within a tier, higher score first.
        def sort_key(h: FAQHit):
            prio = 0 if h.variant in ("original", "expanded") else 1
            return (prio, -h.score)

        best.sort(key=sort_key)
        deduped: List[FAQHit] = []
        seen2 = set()
        for h in best:
            key = (h.intent_id, h.is_paraphrase)
            if key not in seen2:
                seen2.add(key)
                deduped.append(h)
        return deduped[: self.faq_top_k]

    def _query_covered(self, query: str, hit: KBHit) -> bool:
        """True if the hit's text represents the query's subject.

        The query's non-generic tokens must be covered by the hit either via
        stem/specificity or via a Persian<->Latin alias (e.g. نوورپید->novorapid).
        A small number of residual function/verb tokens (رو، ثت، کنم؟ etc.) is
        tolerated as long as the hit covers the majority of content tokens and
        at least one strong/aliased subject term.  Used by the strict KB policy
        so coincidental fuzzy matches (e.g. an eGFR lab entry for an
        app-registration query) are rejected while legitimate answers pass.
        """
        from src.rag.retriever import _tokens
        from src.rag.followups import TERM_ALIASES
        form_to_latin: Dict[str, str] = {}
        persian_forms: List[str] = []
        for latin, forms in TERM_ALIASES.items():
            for f in forms:
                form_to_latin[f.lower()] = latin
                persian_forms.append(f.lower())
        hay = " ".join([hit.search_method or "", hit.codes or "", hit.rahnama or ""])
        hay_lower = hay.lower()
        q_tokens = [t for t in _tokens(query) if t not in _GENERIC_INTENT_WORDS]
        if not q_tokens:
            return True
        uncovered: List[str] = []
        strong_covered = False
        for t in q_tokens:
            if _coverage_specificity(t, hay) > 0 or _coverage_specificity(hay, t) > 0:
                strong_covered = True
                continue
            latin = form_to_latin.get(t.lower())
            if latin and latin.lower() in hay_lower:
                strong_covered = True
                continue
            covered_form = False
            for form in persian_forms:
                if len(form) >= 3 and (form.startswith(t) or t in form):
                    l2 = form_to_latin.get(form)
                    if l2 and l2.lower() in hay_lower:
                        covered_form = True
                        strong_covered = True
                        break
            if covered_form:
                continue
            uncovered.append(t)
        if not uncovered:
            return True
        n_covered = len(q_tokens) - len(uncovered)
        # Tolerate residual FUNCTION words only. If any uncovered token is a
        # content word (not in _FUNCTION_WORDS), the hit does not represent the
        # query's subject -> reject (prevents wrong-domain matches like an eGFR
        # lab entry for an "app prescription" query that lacks "اپ").
        content_uncovered = [t for t in uncovered if t not in _FUNCTION_WORDS]
        if content_uncovered:
            return False
        # All uncovered are function words; accept if at least one strong subject
        # term was covered (the function words carry no identifying content, so
        # any number of them may remain uncovered).
        if content_uncovered:
            return False
        if strong_covered:
            return True
        return False

    def _alias_only_justified(self, query: str, hit: KBHit) -> bool:
        """True if an alias_only hit is a safe answer for ``query``.

        Allowed when the query's non-generic tokens are all covered by the
        hit's text or are generic intent words (e.g. "قیمت ... چنده" -> the
        drug alias is the only specific term).  If the query contains a
        specific term NOT represented by the hit (e.g. "کمر" for a bare
        "mri" alias), returns False -> escalate.
        """
        return self._query_covered(query, hit)

    def _faq_mode_thresholds(self, hit: Optional[FAQHit]):
        """Resolve YAML thresholds for the retrieval mode of ``hit``.

        Mode is chosen from the hit's method: 'bm25-only' -> bm25_only
        (degraded), anything with embeddings/rerank -> hybrid_reranked if a
        reranker was used else dense_bm25.  Falls back to the constructor
        defaults when no YAML thresholds are loaded.
        """
        if self.thresholds is None:
            return None
        method = (getattr(hit, "method", "") or "") if hit is not None else ""
        if "bm25-only" in method or getattr(hit, "degraded", False):
            name = "bm25_only"
        elif "rerank" in method or "rrf" in method:
            name = "hybrid_reranked"
        else:
            name = "dense_bm25"
        return self.thresholds.for_mode(name)

    def _kb_band(self, fuzzy_score: float) -> str:
        """Path A two-band classification (task 1).

        'authoritative' : >= T_high (bypass reranker; answer directly)
        'ambiguous'     : >= T_low and < T_high (compare to Path B / flag
                          cross-insurance mismatch; do not silently override)
        'none'          : < T_low
        """
        if self.thresholds is None:
            # fallback: single threshold (no two-band configured)
            return "authoritative" if fuzzy_score >= self.kb_fuzzy_threshold else "none"
        t_high = self.thresholds.kb_high_fuzzy
        t_low = self.thresholds.kb_low_fuzzy
        if fuzzy_score >= t_high:
            return "authoritative"
        if fuzzy_score >= t_low:
            return "ambiguous"
        return "none"

    @staticmethod
    def _kb_insurance_mismatch(hit: "KBHit", query_insurance: Optional[str]) -> bool:
        """True when the hit's insurance scope does NOT cover the query's insurer
        (and isn't a both-insurances row).  Used to surface a cross-insurance
        mismatch warning instead of silently overriding the insurer."""
        if not query_insurance:
            return False
        hit_ins = (hit.insurance_type or "").strip()
        if not hit_ins or hit_ins == "هردو بیمه":
            return False  # wildcard / both-insurances covers any
        # Normalize a couple of common spellings.
        def norm(x: str) -> str:
            x = (x or "").lower()
            return x.replace("تی", "ت").replace("ک", "ك")

        q = norm(query_insurance)
        h = norm(hit_ins)
        if q in h or h in q:
            return False
        # specific insurer vs a different specific insurer
        return True

    def _strict_best_kb(
        self, hits: List[KBHit], query: str, query_insurance: Optional[str] = None
    ) -> Optional[KBHit]:
        """Return the best KB hit safe to answer under STRICT policy.

        Requires a confident hit from an 'original'/'expanded' variant whose
        text COVERS the query's distinctive terms (so a coincidental fuzzy
        match like id=263 for an app-registration query is rejected).  If no
        such hit exists, may accept a confident 'alias_only' hit ONLY when the
        original query is fully explained by it (see _alias_only_justified).
        Otherwise None -> caller escalates (never a closest-guess).
        """
        justify_q = _followups.expand_query_aliases(query)
        # Phase 2 (task 1): two-band Path A selection.
        #   - authoritative (>=T_high): answer directly (bypass reranker).
        #   - ambiguous (T_low..T_high): only accept if it fully covers the query
        #     AND has no cross-insurance mismatch vs the query's insurer; never
        #     silently override an authoritative/different-scope hit.
        # Resets the band/mismatch observability for the route.
        self._last_kb_band = "none"
        self._last_kb_mismatch = False
        # Prefer authoritative covering hits.
        for h in hits:
            band = self._kb_band(h.fuzzy_score)
            if band != "authoritative":
                continue
            if h.variant not in ("original", "expanded"):
                continue
            if (h.fuzzy_score / 100.0) >= self.conf_threshold and (
                self._query_covered(query, h) or self._query_covered(justify_q, h)
            ):
                self._last_kb_band = "authoritative"
                return h
        # Ambiguous band: accept only if fully covering and no insurance mismatch.
        for h in hits:
            band = self._kb_band(h.fuzzy_score)
            if band != "ambiguous":
                continue
            if h.variant not in ("original", "expanded"):
                continue
            if (h.fuzzy_score / 100.0) >= self.conf_threshold and (
                self._query_covered(query, h) or self._query_covered(justify_q, h)
            ):
                if self._kb_insurance_mismatch(h, query_insurance):
                    # surface mismatch, do NOT silently override -> skip this hit
                    self._last_kb_band = "ambiguous_mismatch"
                    self._last_kb_mismatch = True
                    continue
                self._last_kb_band = "ambiguous"
                return h
        # No confident original/expanded covering hit: allow an unambiguous
        # alias_only hit when the query is fully explained by it.
        for h in hits:
            if h.variant == "alias_only" and (h.fuzzy_score / 100.0) >= self.conf_threshold:
                if self._alias_only_justified(justify_q, h):
                    self._last_kb_band = "alias_only"
                    return h
        self._last_kb_band = "none"
        return None

    def _strict_best_faq(self, hits: List[FAQHit], query: str) -> Optional[FAQHit]:
        """Return the best FAQ hit safe to answer under STRICT policy.

        Requires a confident (>= threshold) 'original'/'expanded' hit that
        COVERS the query's distinctive terms (so an incidental SIAM match for a
        tracking query is rejected), and that beats the next different-intent
        candidate by a margin (or is very confident).  Otherwise None -> the
        caller escalates rather than guessing.
        """
        from src.rag.retriever import _tokens
        from src.rag.followups import TERM_ALIASES
        form_to_latin: Dict[str, str] = {}
        persian_forms: List[str] = []
        for latin, forms in TERM_ALIASES.items():
            for f in forms:
                form_to_latin[f.lower()] = latin
                persian_forms.append(f.lower())

        def hit_text(h: FAQHit) -> str:
            # Include the specific matched utterance (a paraphrase's own
            # question) alongside the shared parent question, so a paraphrase's
            # distinctive terms (e.g. "رهگیری") count for coverage.
            return " ".join(
                [h.intent_question or "", h.utterance_text or "", h.answer_text or ""]
            )

        def covered(q: str, h: FAQHit) -> bool:
            hay = hit_text(h)
            hay_lower = hay.lower()
            for t in _tokens(q):
                if t in _GENERIC_INTENT_WORDS:
                    continue
                # Tolerate Persian verb/action endings ("بگیرم/بگیر/بگیرید",
                # "بدم/بفرست", "چطور/چگونه", "لازم/میخوام") and function words
                # ("رو/را/به/در/از/برای/با/و/که") - they describe the action or
                # are grammatical, not the subject, and must not block a correct
                # intent match (e.g. "کد پیگیری نسخهام رو چطور بگیرم" -> 27).
                if t in _FAQ_ACTION_WORDS or t in _FUNCTION_WORDS or t in _FAQ_ACTION_STEMS:
                    continue
                if t in _FAQ_QUESTION_WORDS:
                    # "کجا/چرا/چقدر/چند" describe the ask, not the subject.
                    continue
                if _coverage_specificity(t, hay) > 0 or _coverage_specificity(hay, t) > 0:
                    continue
                latin = form_to_latin.get(t.lower())
                if latin and latin.lower() in hay_lower:
                    continue
                covered_form = False
                for form in persian_forms:
                    if len(form) >= 3 and (form.startswith(t) or t in form):
                        l2 = form_to_latin.get(form)
                        if l2 and l2.lower() in hay_lower:
                            covered_form = True
                            break
                if covered_form:
                    continue
                # Tolerate a bare verb stem whose verb family is an action word.
                if t in _FAQ_ACTION_STEMS:
                    continue
                return False
            return True

        strong = [h for h in hits if h.variant in ("original", "expanded")]
        if not strong:
            return None
        covering = [h for h in strong if covered(query, h)]
        if covering:
            # If the query is clearly about a prescription re-feed/tracking code
            # ("کد پیگیری/رهگیری/ارسال نسخه") and a tracking-intent hit (one
            # whose text mentions پیگیری/رهگیری/tracking) covers it, prefer it
            # over a higher-scoring but off-topic hit (e.g. SIAM).  This is a
            # semantic disambiguation, not a threshold change - the tracking
            # hit must still cover the query and be acceptable-confidence.
            def _is_tracking_hit(h: "FAQHit") -> bool:
                # Include the matched utterance (paraphrase) so a tracking
                # term present only in the specific phrasing still counts.
                txt = " ".join(
                    [h.intent_question or "", h.utterance_text or "", h.answer_text or ""]
                )
                tl = txt.lower()
                return any(k in tl for k in (
                    "پیگیری", "رهگیری", "tracking", "track", "کد رهگیری",
                    "کد پیگیری", "ارسال کد", "code رهگیری"))

            tracking = [h for h in covering if _is_tracking_hit(h)]
            if tracking and _query_has_tracking_intent(query):
                # Among tracking-intent hits that cover the query, take the
                # highest-scoring one.  Retrieval now boosts tracking rows for
                # tracking queries, so the correct intent normally tops the
                # list; here we only break ties/select among covering tracking
                # hits.  A tracking hit must still clear the STRICT confidence
                # threshold - the boost is a ranking signal, not a policy change.
                tracking.sort(key=lambda h: h.score, reverse=True)
                ttop = tracking[0]
                thr_t = self._faq_mode_thresholds(ttop) or self
                if ttop.score >= thr_t.conf_threshold:
                    return ttop
                # NOTE (Phase 2): we do NOT lower the confidence threshold for
                # tracking.  If the top tracking hit is below threshold (e.g. no
                # dense semantic model to lift it via RRF), the strict policy
                # escalates rather than answer low-confidence.  In a deployment
                # with a real dense encoder, the hybrid/RRF fusion raises the
                # tracking hit above threshold and it resolves here.
            covering.sort(key=lambda h: h.score, reverse=True)
            top = covering[0]
            thr = self._faq_mode_thresholds(top) or self
            thr_conf = thr.conf_threshold
            thr_margin = thr.faq_margin
            thr_high = thr.faq_high_conf
            thr_accept = thr.faq_margin_accept
            if top.score < thr_conf:
                return None
            second = None
            for h in covering[1:]:
                if h.intent_id != top.intent_id:
                    second = h
                    break
            margin_ok = (second is None) or (top.score - second.score >= thr_margin)
            high_conf_ok = top.score >= thr_high
            if margin_ok or high_conf_ok or top.score >= thr_accept:
                return top
            return None
        # No covering hit: fall back to margin-based acceptance (may still be
        # ambiguous -> escalate).
        strong.sort(key=lambda h: h.score, reverse=True)
        top = strong[0]
        thr = self._faq_mode_thresholds(top) or self
        if top.score < thr.conf_threshold:
            return None
        second = None
        for h in strong[1:]:
            if h.intent_id != top.intent_id:
                second = h
                break
        margin_ok = (second is None) or (top.score - second.score >= thr.faq_margin)
        high_conf_ok = top.score >= thr.faq_high_conf
        if margin_ok or high_conf_ok:
            return top
        return None

    # ------------------------------------------------------------------ #
    def _maybe_llm_rephrase(self, query: str) -> Tuple[str, bool, str]:
        """Optionally use the LLM to normalize/rephrase the query (Phase 4).

        GATED and BOUNDED:
          * Only runs when ``self.rephrase_enabled`` is True (default False),
            i.e. the deterministic path is authoritative unless explicitly
            opted in.
          * Bounded by the profile's ``llm_rephrase_timeout_ms`` (via
            ``rephrase_budget``) and the end-to-end budget -- never a fixed
            inline stub like 150-400ms.
          * The LLM only produces a search hint; codes/numbers are still
            extracted deterministically and validated against retrieved sources
            by ``validator.validate_grounding`` before any answer is returned.

        Returns ``(rephrased_query, llm_invoked, degraded_reason)``.  If offline
        or disabled we fall back to the original query.
        """
        # Phase 4: master gate.  Deterministic only unless explicitly enabled.
        if not self.rephrase_enabled:
            return query, False, ""
        # No LLM configured at all -> deterministic only.
        if self._llm is None and self._llm_config is None:
            return query, False, ""
        if self._llm_config is None:  # pragma: no cover - defensive
            return query, False, ""
        try:
            cfg = self._llm_config
            # Phase 4: use the profile-bounded rephrase timeout, not an inline stub.
            try:
                from config.runtime import rephrase_budget

                timeout_s = rephrase_budget(cfg)
            except Exception:
                timeout_s = min(getattr(cfg, "timeout_s", 5.0), 5.0)
            if timeout_s <= 0:
                # Rephrase disabled at the budget level -> stay deterministic.
                return query, False, ""
            # We only ask the LLM to emit a short normalized search hint (no
            # codes).  If it degrades, we keep the original query.
            from src.llm.client import chat as _chat

            msgs = [
                {"role": "system", "content": "Return only a short normalized search hint for this patient question. Do not include any codes, IDs, or numbers."},
                {"role": "user", "content": query},
            ]
            res = _chat(
                msgs,
                cfg,
                timeout_s=timeout_s,
                fallback=query,
            )
            if res.ok and res.content:
                return res.content.strip(), True, ""
            return query, True, res.reason or "llm degraded"
        except Exception as e:  # pragma: no cover - defensive
            return query, True, f"llm error: {e}"

    # ------------------------------------------------------------------ #
    # Phase 4: deterministic answer validation (grounding gate).
    # ------------------------------------------------------------------ #
    def _validate_answer(
        self,
        answer: str,
        sources: List[Dict[str, Any]],
    ) -> Tuple[bool, str]:
        """Grounding-gate a deterministic answer against retrieved sources.

        Returns ``(ok, reason)``.  When ``self.validate_answers`` is False the
        check is skipped (ok=True).  Extracts codes/ranges/URLs and requires
        each to appear verbatim in the joined source text.  Used so the
        deterministic templates cannot invent codes/numbers.
        """
        if not self.validate_answers:
            return True, ""
        if not answer:
            return True, ""
        try:
            from src.rag.validator import validate_grounding

            source_texts = []
            for s in sources:
                if not isinstance(s, dict):
                    continue
                # Gather every text-ish field from the source.
                for k in ("search_method", "rahnama", "codes", "answer_text",
                          "intent_question", "parent_answer"):
                    v = s.get(k)
                    if v:
                        source_texts.append(str(v))
            res = validate_grounding(answer, source_texts)
            if res.ok:
                return True, ""
            violations = "; ".join(f"{v.kind}:{v.token}" for v in res.violations[:5])
            return False, f"ungrounded tokens: {violations}"
        except Exception as e:  # pragma: no cover - defensive
            # Never let the validator itself break routing; treat as degraded
            # but allow the answer through with a warning.
            return True, f"validator error: {e}"

    # ------------------------------------------------------------------ #
    def _load_session_context(
        self,
        session_id: Optional[str],
    ) -> Dict[str, Any]:
        """Load a session (or a fresh one) and return its context dict.

        Returns a dict with keys: session_id, turns, slots, last_route,
        last_confidence.  The caller should pass this as `context` to `route`
        and persist the result via save_turn after a reply.
        """
        if not session_id:
            session_id = _sessions.new_session_id()
        sess = _sessions.load_session(self.db_path, session_id)
        return {
            "session_id": sess["session_id"],
            "turns": sess.get("turns") or [],
            "slots": sess.get("slots") or {},
            "last_route": sess.get("last_route"),
            "last_confidence": sess.get("last_confidence"),
        }

    def _run_single(
        self,
        query: str,
        *,
        insurance_chip: Optional[str],
        insurance_query: Optional[str],
        allow_llm: bool,
        insurance_provided: Optional[bool],
        context: Optional[Dict[str, Any]],
    ) -> RouterResult:
        """Core routing for a single (non-compound) query; see `route`."""
        # Strip a leading action word ("ثبت/register/تایپ") only when the query
        # also contains a real item keyword (drug/exam/code), e.g.
        # "ثبت نوورپید" -> "novorapid".  We do NOT strip for operational
        # phrasings like "ثبت نسخه" / "ثبت نام" / "ثبت رمز" where "ثبت" is the
        # intent itself.
        if self._starts_with_item_action(query):
            query = self._strip_item_actions(query)
        # Expand Persian/transliterated terms to Latin KB keywords so the
        # deterministic lookup matches (alias expansion, no invented codes).
        effective_query = _followups.expand_query_aliases(query)
        # 1) Resolve insurance slot (session inheritance applied by caller)
        if insurance_provided is None:
            insurance_provided = (
                insurance_chip is not None or bool(insurance_query)
            )
        insurance_type, ins_err = resolve_insurance_for_query(
            insurance_query, insurance_chip, insurance_provided=insurance_provided
        )

        result = RouterResult(
            route="escalation",
            insurance_type=insurance_type,
            insurance_error=ins_err,
        )

        # 2) Optional LLM rephrase (bounded; never produces codes)
        effective_query = query
        if allow_llm:
            effective_query, llm_invoked, llm_degraded = self._maybe_llm_rephrase(query)
            result.llm_invoked = llm_invoked
            if llm_degraded:
                result.degraded_fallback = True
                result.degraded_reason = llm_degraded

        # 3) Insurance slot error -> escalate immediately
        if ins_err is not None:
            result.route = "escalation"
            result.escalation_reason = ins_err
            self._maybe_log_pending(query, result, context=context)
            return result

        # 4) Try deterministic KB lookup first (drug/code queries).
        # Pass the ORIGINAL query; _kb_route/_faq_route try alias variants.
        kb_hits = self._kb_route(query, insurance_type)
        # STRICT POLICY: answer only from a confident original/expanded hit.
        # A hit that exists ONLY via the broad alias_only variant (with no
        # confident original/expanded match) must NOT be answered - escalate.
        strict_kb = self._strict_best_kb(kb_hits, query, insurance_type)
        if strict_kb is not None:
            best = strict_kb
            result.route = "kb"
            result.kb_band = getattr(self, "_last_kb_band", "none")
            result.cross_insurance_mismatch = bool(getattr(self, "_last_kb_mismatch", False))
            result.answer_text = best.search_method or ""
            if best.codes:
                result.answer_text = (result.answer_text + "\n" if result.answer_text else "") + f"[codes] {best.codes}"
            if best.rahnama:
                result.answer_text = (result.answer_text + "\n" if result.answer_text else "") + f"[guide] {best.rahnama}"
            result.sources = [
                {
                    "type": "kb_entry",
                    "id": best.id,
                    "insurance_type": best.insurance_type,
                    "search_method": best.search_method,
                    "codes": best.codes,
                    "rahnama": best.rahnama,
                    "fuzzy_score": best.fuzzy_score,
                    "glossary_matches": best.glossary_matches,
                }
            ]
            result.confidence = min(1.0, best.fuzzy_score / 100.0)
            if result.confidence < self.conf_threshold:
                result.route = "escalation"
                result.escalation_reason = f"kb low confidence ({result.confidence:.2f})"
                self._maybe_log_pending(query, result, context=context)
                return result
            # Phase 4: grounding gate for deterministic templates (codes/search).
            ok, reason = self._validate_answer(result.answer_text, result.sources)
            if not ok:
                result.route = "escalation"
                result.degraded_fallback = True
                result.degraded_reason = reason
                result.escalation_reason = f"kb grounding failed: {reason}"
                self._maybe_log_pending(query, result, context=context)
                return result
            return result

        # 5) Try FAQ hybrid retrieval (original query; variants inside).
        faq_hits = self._faq_route(query)
        # STRICT POLICY: answer only from a confident, covering original/expanded
        # FAQ hit; ambiguous/wrong matches escalate instead of guessing.
        best = self._strict_best_faq(faq_hits, query)
        if best is not None:
            result.route = "faq"
            result.answer_text = best.answer_text or ""
            result.sources = [
                {
                    "type": "faq_utterance",
                    "utterance_id": best.intent_id,
                    "intent_id": best.intent_id,
                    "intent_question": best.intent_question,
                    "answer_text": best.answer_text,
                    "agent_name": best.agent_name,
                    "score": best.score,
                    "method": best.method,
                    "is_paraphrase": best.is_paraphrase,
                }
            ]
            result.confidence = best.score
            # Phase 1: flag the explicit degraded BM25-only mode (the old
            # hash-embedding fallback is retired).  Surfaced for observability.
            if (best.method or "") in ("bm25-only",) or getattr(best, "degraded", False):
                result.degraded_fallback = True
                result.degraded_reason = f"degraded bm25-only mode (method={best.method})"
            return result

        # 6) No hits -> escalation
        result.route = "escalation"
        if not result.degraded_fallback:
            result.degraded_reason = "no retrieval hits"
        result.escalation_reason = result.escalation_reason or "no kb/faq hits"
        self._maybe_log_pending(query, result, context=context)
        return result

    # Leading action/verb words that describe the requested action rather
    # than the item itself ("ثبت نسخه" -> the item is the drug, not "register").
    _ITEM_ACTION_WORDS = {
        "ثبت", "ثبتکنم", "ثبت کنید", "ثبتکردم", "ثبت کردن", "ثبت شود",
        "تایپ", "تایپ کنم", "تایپ کنید", "تایپکردن", "تایپ شود", "تایپ کردن",
        "register", "registers", "registered", "type", "types",
    }

    def _strip_item_actions(self, query: str) -> str:
        """Remove leading action words ("ثبت/register") from an item query.

        "ثبت نوورپید" -> "novorapid" so the item is retrieved cleanly; the
        action itself is handled by the operational/compound path.
        """
        q = str(query or "").strip()
        if not q:
            return q
        # Drop a leading action word/phrase (word or two) up to the first
        # substantive token that starts with a letter/digit/Persian char and
        # is not itself an action word.
        tokens = q.split()
        out: List[str] = []
        skipped_action = False
        action_continuers = {"کن", "کنم", "کنید", "کن", "کرد", "کردم", "میکنه", "میشه", "باشه", "شده"}
        for tok in tokens:
            core = tok.strip("؟!.,:؛")
            low = core.lower()
            if not skipped_action and (low in self._ITEM_ACTION_WORDS or low.rstrip("؟!.,:؛") in self._ITEM_ACTION_WORDS):
                skipped_action = True
                continue
            if skipped_action and low in action_continuers:
                # trailing verb continuer after the action word (e.g. "تایپ کن")
                continue
            out.append(tok)
        stripped = " ".join(out).strip()
        # Only use the stripped form if it still has a substantive token left.
        if stripped and len(_tokens(stripped)) >= 1:
            return stripped
        return q

    # Operational nouns where "ثبت" is the intent itself (register a record /
    # password / SIAM), NOT an action on an item.  Do not strip before these.
    _OPERATIONAL_NOUNS = (
        "نسخه", "رمز", "ثبت نام", "ثبتنم", "ثبت کنید", "ثبت کردن",
        "سین", "سیام", "احراز", "اتصال", "متصل", "واسطه", "ثبت نسخه",
        "رمز عبور", "ثبت کد",
    )

    def _starts_with_item_action(self, query: str) -> bool:
        """True if ``query`` starts with an action word AND (after it) contains
        an item keyword, e.g. "ثبت نوورپید".  False for operational phrasings
        like "ثبت نسخه" / "ثبت نام" / "ثبت رمز" where "ثبت" is the intent."""
        q = str(query or "").strip()
        if not q:
            return False
        tokens = q.split()
        # Locate the leading action word (first token).
        first = tokens[0].strip("؟!.,:؛")
        if first.lower() not in self._ITEM_ACTION_WORDS:
            return False
        from src.rag.followups import ITEM_KEYWORDS
        # Scan the REMAINDER for an operational noun vs an item keyword.
        # "ثبت نام/ثبت نسخه/ثبت رمز/ثبت سین/ثبت سیام" -> operational (no strip).
        # "ثبت نوورپید/ثبت سدیم/ثبت ام آر" -> item action (strip).
        for tok in tokens[1:]:
            core = tok.strip("؟!.,:؛").lower()
            if any(core == n or core.startswith(n) for n in self._OPERATIONAL_NOUNS):
                return False
        for tok in tokens[1:]:
            core = tok.strip("؟!.,:؛").lower()
            if any(core == kw or core.startswith(kw) or kw in core
                   for kw in ITEM_KEYWORDS if len(kw) >= 3):
                return True
        return False

    def _compose_compound(
        self,
        item_query: str,
        op_query: str,
        *,
        insurance_chip: Optional[str],
        insurance_query: Optional[str],
        allow_llm: bool,
        insurance_provided: Optional[bool],
        context: Optional[Dict[str, Any]],
        min_sub_confidence: Optional[float] = None,
    ) -> RouterResult:
        """Run an item sub-query and an operational sub-query; merge results.

        Answers the answerable part(s).  If either sub-part cannot be answered,
        the result escalates with combined context so a human can handle both.
        """
        # Strip leading action/verb words ("ثبت", "ثبت کنم", "register") from the
        # item sub-query: they describe the action, not the item, and polluting
        # the query with them can push the real item out of the retrieval top-k.
        item_query = self._strip_item_actions(item_query)
        item_res = self._run_single(
            item_query,
            insurance_chip=insurance_chip,
            insurance_query=insurance_query,
            allow_llm=allow_llm,
            insurance_provided=insurance_provided,
            context=context,
        )
        op_res = self._run_single(
            op_query,
            insurance_chip=insurance_chip,
            insurance_query=insurance_query,
            allow_llm=allow_llm,
            insurance_provided=insurance_provided,
            context=context,
        )

        merged = RouterResult(
            route="escalation",
            insurance_type=item_res.insurance_type or op_res.insurance_type,
        )
        parts: List[str] = []
        sources: List[Dict[str, Any]] = []
        any_answer = False

        # Item part
        if item_res.route in ("kb", "faq") and item_res.answer_text:
            any_answer = True
            parts.append(f"[item] {item_res.answer_text}")
            sources.extend(item_res.sources)
        # Operational part
        if op_res.route in ("kb", "faq") and op_res.answer_text:
            any_answer = True
            parts.append(f"[operational] {op_res.answer_text}")
            sources.extend(op_res.sources)
        else:
            # Operational part unanswerable -> note it (will escalate overall
            # unless the item part already answered; we still surface it).
            parts.append(f"[operational] (needs review: {op_res.escalation_reason or 'no answer'})")

        merged.answer_text = "\n\n".join(parts)
        merged.sources = sources
        # Phase 3: compound uses min(sub-query confidences), NOT max.  A
        # compound is only fully answered when EVERY sub-query clears the
        # threshold; a weak part (even if the other is strong) must not be
        # hidden by the stronger sibling.
        sub_confs: Dict[str, float] = {}
        if item_res.route in ("kb", "faq"):
            sub_confs["item"] = float(item_res.confidence)
        if op_res.route in ("kb", "faq"):
            sub_confs["operational"] = float(op_res.confidence)
        merged.sub_query_confidences = sub_confs
        merged.min_sub_confidence = min(sub_confs.values()) if sub_confs else 0.0

        # Phase 3: explicit cross-insurance mismatch warning for compound routes
        # (surface when either sub-part hit a KB row scoped to a different insurer).
        warnings: List[str] = []
        for _label, _r in (("item", item_res), ("operational", op_res)):
            if getattr(_r, "cross_insurance_mismatch", False):
                warnings.append(
                    f"cross-insurance mismatch ({_label} part): "
                    f"hit scoped to a different insurer than the query's "
                    f"{merged.insurance_type!r}"
                )
        if item_res.insurance_error:
            warnings.append(f"insurance_error (item): {item_res.insurance_error}")
        if op_res.insurance_error:
            warnings.append(f"insurance_error (operational): {op_res.insurance_error}")
        merged.insurance_mismatch_warning = "; ".join(warnings)

        merged.degraded_fallback = item_res.degraded_fallback or op_res.degraded_fallback
        merged.degraded_reason = item_res.degraded_reason or op_res.degraded_reason
        merged.llm_invoked = item_res.llm_invoked or op_res.llm_invoked

        # Phase 3: min(sub) gate.  If any answered sub-query is below the
        # threshold we escalate (or refuse to answer on its own), rather than
        # emitting a confident merged answer from the max.
        gate_threshold = (
            self.min_sub_confidence if min_sub_confidence is None else float(min_sub_confidence)
        )
        min_gate_ok = (
            (not sub_confs) or merged.min_sub_confidence >= gate_threshold
        )
        if not min_gate_ok:
            # Escalate even if a sibling answered strongly: the weak part is not
            # safe to answer on its own and cannot be merged silently.
            merged.route = "escalation"
            merged.sub_confidence_gate = True
            weak = [k for k, v in sub_confs.items() if v < gate_threshold]
            merged.escalation_reason = (
                "compound: sub-query below threshold "
                f"({weak}=min {merged.min_sub_confidence:.2f} < {gate_threshold:.2f})"
            )
            self._maybe_log_pending(f"{item_query} || {op_query}", merged, context=context)
            return merged

        if not any_answer or (item_res.route == "escalation" and op_res.route == "escalation"):
            # Neither part answerable -> escalate with combined context.
            merged.route = "escalation"
            merged.escalation_reason = "compound: no answerable part"
            self._maybe_log_pending(f"{item_query} || {op_query}", merged, context=context)
        elif item_res.route == "escalation":
            # Item unanswerable but operational answered -> answer operational,
            # but flag for review of the item part.
            merged.route = "escalation"
            merged.escalation_reason = f"compound: item part needs review ({item_res.escalation_reason})"
            # Still surface the operational answer but escalate for the item part.
            self._maybe_log_pending(f"{item_query} || {op_query}", merged, context=context)
        elif op_res.route == "escalation":
            # Operational unanswerable but item answered -> answer item, escalate
            # the operational part.
            merged.route = "escalation"
            merged.escalation_reason = f"compound: operational part needs review ({op_res.escalation_reason})"
            self._maybe_log_pending(f"{item_query} || {op_query}", merged, context=context)
        else:
            merged.route = "kb" if item_res.route == "kb" else "faq"
        return merged

    # ------------------------------------------------------------------ #
    def route(
        self,
        query: str,
        *,
        insurance_chip: Optional[str] = None,
        insurance_query: Optional[str] = None,
        allow_llm: bool = True,
        insurance_provided: Optional[bool] = None,
        context: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
    ) -> RouterResult:
        """Route a single doctor query.

        Parameters
        ----------
        query:
            The patient/doctor question text.
        insurance_chip:
            UI chip label from INSURANCE_CHIPS keys (e.g. "سلامت").  "همه"
            is a valid explicit wildcard.
        insurance_query:
            Raw insurance string (used when no chip is provided).
        allow_llm:
            Whether to attempt an LLM rephrase (bounded).  When False, the
            router is purely deterministic (recommended for strict no-invention).
        insurance_provided:
            Whether any insurance context was supplied.  When None, inferred:
            True if a chip (incl. "همه") or insurance_query is given, else
            False -> the router escalates (missing insurance_type) instead of
            silently assuming "همه".
        context:
            Optional conversation context: ``session_id`` and ``recent_turns``
            (list of {role, content}).  When escalating, these are persisted
            into the pending_questions HITL record.
        session_id:
            Optional explicit session id.  When provided (or passed via
            ``context["session_id"]``), the router loads the session, inherits
            its ``insurance_type`` when the current message does not name one,
            resolves follow-up patterns, handles compound queries, and (via the
            caller) can persist the reply with ``save_turn``.
        """
# Resolve the effective session id.  When the caller passes a
        # session_id (multi-turn) we load/continue it and persist the exchange.
        # For standalone single-shot queries with no session_id we mint one for
        # the return value but SKIP the session load/save on the fast path
        # unless the call escalates (which needs the context for HITL).
        explicit_session = session_id or (context or {}).get("session_id")
        # Phase 3 task 4: per-decision id + KB version for decision_logs.
        query_id = uuid.uuid4().hex
        kb_version = _kb_version_for(self.db_path)
        sess_id = explicit_session or _sessions.new_session_id()
        effective_context = dict(context or {})
        effective_context.setdefault("session_id", sess_id)
        if explicit_session:
            # Multi-turn: load the existing session (or create it) to inherit
            # slots/turns and to append the reply.
            sess_ctx = self._load_session_context(sess_id)
            sess_id = sess_ctx["session_id"]
            effective_context.setdefault("session_id", sess_id)
            effective_context.setdefault("recent_turns", sess_ctx.get("turns") or [])
        else:
            # Standalone: don't load a session (fast path); we'll only persist
            # if this escalates (handled in _maybe_log_pending via the minted id).
            sess_ctx = None
        sess_id = sess_id or _sessions.new_session_id()

        # Session slots for follow-up/inheritance.
        sess_slots: Dict[str, Any] = (sess_ctx or {}).get("slots") or {}

        # Resolve follow-up plan (insurance switch / operational / compound /
        # vague carry-over to the last intent/topic).
        plan = _followups.resolve_followup(
            query, sess_slots, prior_topic=sess_slots.get("last_topic"),
        )
        prior_topic = sess_slots.get("item_name") or sess_slots.get("last_topic")
        # Re-resolve with prior topic if the plan didn't set carry-over.
        if sess_ctx and not plan.insurance_override and not plan.operational:
            plan2 = _followups.resolve_followup(
                query, sess_slots, prior_topic=prior_topic,
            )
            if plan2.insurance_override or plan2.operational or plan2.compound or plan2.carry_over_topic:
                plan = plan2

        # Determine the effective insurance: explicit > follow-up override > session.
        effective_chip = insurance_chip
        effective_query = query
        if plan.insurance_override:
            # Message switches insurance (or references it).
            effective_chip = None
            insurance_query = plan.insurance_override
            insurance_provided = True
        elif sess_ctx and not insurance_provided and sess_slots.get("insurance_type"):
            # Inherit the session's insurance when the message doesn't name one.
            insurance_query = sess_slots.get("insurance_type")
            insurance_provided = True

        # Compound query: run item + operational parts and merge.
        if plan.compound and plan.additional_query:
            # Split into item/op parts.
            parts = _followups.split_compound(query)
            item_q = parts.get("item_part") or query
            op_q = parts.get("op_part") or plan.additional_query
            result = self._compose_compound(
                item_q,
                op_q,
                insurance_chip=effective_chip,
                insurance_query=insurance_query,
                allow_llm=allow_llm,
                insurance_provided=insurance_provided,
                context=effective_context,
                min_sub_confidence=self.min_sub_confidence,
            )
            # Persist the exchange into the session (best-effort).  Only when the
            # caller is in a multi-turn session OR this escalated (so the
            # pending record carries context); standalone fast path skips it.
            if explicit_session or result.route == "escalation":
                try:
                    _sessions.save_turn(
                        self.db_path,
                        sess_id,
                        user_message=query,
                        assistant_reply=result.answer_text or "",
                        slots={
                            "insurance_type": result.insurance_type,
                            "item_name": plan and prior_topic,
                            "last_route": result.route,
                            "last_confidence": result.confidence,
                            "last_intent_id": (result.sources[0].get("intent_id") if result.sources else None),
                            "last_topic": (_extract_item_topic(result.sources[0])
                                          or result.sources[0].get("intent_question")
                                          or result.sources[0].get("search_method")
                                          or result.answer_text or "")[:200] if result.sources else None,
                        },
                        last_route=result.route,
                        last_confidence=result.confidence,
                    )
                except Exception:
                    pass
            result.metadata["session_id"] = sess_id
            return result
        # Non-compound: run the single query (possibly with inherited insurance
        # and a carried-over prior topic for vague follow-ups).
        run_query = plan.carry_query if (plan.carry_over_topic and plan.carry_query) else query
        result = self._run_single(
            run_query,
            insurance_chip=effective_chip,
            insurance_query=insurance_query,
            allow_llm=allow_llm,
            insurance_provided=insurance_provided,
            context=effective_context,
        )
        # Persist the exchange into the session (best-effort) so follow-ups
        # and escalations carry context.  Skip the write on the standalone
        # fast path (no explicit session, not escalating).
        if explicit_session or result.route == "escalation":
            try:
                _sessions.save_turn(
                    self.db_path,
                    sess_id,
                    user_message=query,
                    assistant_reply=result.answer_text or "",
                    slots={
                        "insurance_type": result.insurance_type,
                        "item_name": prior_topic,
                        "last_route": result.route,
                        "last_confidence": result.confidence,
                        "last_intent_id": (result.sources[0].get("intent_id") if result.sources else None),
                        "last_topic": (_extract_item_topic(result.sources[0])
                                          or result.sources[0].get("intent_question")
                                          or result.sources[0].get("search_method")
                                          or "")[:200] if result.sources else None,
                    },
                    last_route=result.route,
                    last_confidence=result.confidence,
                )
            except Exception:
                pass
        if sess_id:
            result.metadata["session_id"] = sess_id
        result.metadata["query_id"] = query_id
        result.metadata["kb_version"] = kb_version
        self._log_decision(
            query=query,
            result=result,
            session_id=sess_id,
            slots=sess_slots,
            plan=plan,
        )
        return result

    # ------------------------------------------------------------------ #
    # Phase 3 task 4: structured decision logging (PII-redacted before write)
    # ------------------------------------------------------------------ #
    def _log_decision(
        self,
        *,
        query: str,
        result: "RouterResult",
        session_id: Optional[str],
        slots: Optional[Dict[str, Any]] = None,
        plan: Optional[Any] = None,
    ) -> None:
        """Persist a structured decision row (best-effort, never raises).

        Records query_id/session_id/normalized_query/slots/path_scores/route/
        confidence/degraded/latency_ms_json/kb_version, with PII redaction
        applied by the DecisionLogger before the write.
        """
        try:
            logger = getattr(self, "_decision_logger", None)
            if logger is None:
                return
            # path_scores: gather whatever provenance we have (kb band, sources).
            path_scores: Dict[str, Any] = {}
            if getattr(result, "kb_band", ""):
                path_scores["kb_band"] = result.kb_band
            if getattr(result, "cross_insurance_mismatch", False):
                path_scores["cross_insurance_mismatch"] = True
            if result.sources:
                path_scores["n_sources"] = len(result.sources)
            if plan is not None:
                path_scores["compound"] = bool(getattr(plan, "compound", False))
                path_scores["operational"] = bool(getattr(plan, "operational", False))
            # latency breakdown (wall clock vs confidence) when available.
            latency_ms_json = {
                "route_ms": getattr(result, "metadata", {}).get("route_ms"),
                "confidence": round(float(result.confidence or 0.0), 6),
            }
            latency_ms_json = {k: v for k, v in latency_ms_json.items() if v is not None}
            logger.log(
                query_id=getattr(result, "metadata", {}).get("query_id"),
                session_id=session_id,
                normalized_query=query,
                slots=slots,
                path_scores=path_scores,
                route=result.route,
                confidence=result.confidence,
                degraded=bool(result.degraded_fallback),
                latency_ms_json=latency_ms_json,
                kb_version=getattr(result, "metadata", {}).get("kb_version"),
            )
        except Exception:
            # Logging must never break routing.
            pass

    # ------------------------------------------------------------------ #
    def _maybe_log_pending(
        self,
        query: str,
        result: RouterResult,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self.log_pending:
            return
        try:
            from src.rag import hitl

            ctx = context or {}
            slots = hitl.extract_slots(query, result.insurance_type)
            session_id = ctx.get("session_id") or _extract_session_id(ctx)
            recent_turns = ctx.get("recent_turns") or []
            inserted = log_pending_query(
                self.db_path,
                query,
                intent_id=None,
                route=result.route,
                confidence=result.confidence,
                reason=result.escalation_reason or result.degraded_reason or "",
                session_id=session_id,
                slots=slots,
                recent_turns=recent_turns,
            )
            result.pending_logged = inserted
            # Surface the session id and slots on the result for callers/UI.
            if inserted or True:
                result.metadata.setdefault("pending_session_id", session_id)
                result.metadata["pending_slots"] = slots
        except Exception:
            # Logging must never break routing.
            result.pending_logged = False

    # ------------------------------------------------------------------ #
    # Readiness / health check
    # ------------------------------------------------------------------ #
    def readiness_check(self) -> Dict[str, Any]:
        """Return a readiness report for the router + KB (never raises)."""
        report: Dict[str, Any] = {"ok": False, "checks": {}, "llm": None}
        try:
            exists = os.path.exists(self.db_path)
            report["checks"]["db_exists"] = exists
            if not exists:
                return report
            conn = sqlite3.connect(self.db_path)
            try:
                tables = {r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
                required = {"kb_entries", "faq_intents", "faq_utterances",
                            "glossary_terms", "pending_questions"}
                report["checks"]["required_tables"] = required.issubset(tables)
                report["checks"]["missing_tables"] = sorted(required - tables)
                report["checks"]["counts"] = {
                    t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in ("kb_entries", "faq_intents", "faq_utterances",
                              "pending_questions") if t in tables
                }
            finally:
                conn.close()
            try:
                report["checks"]["faq_retriever"] = self._get_faq_retriever() is not None
            except Exception as e:
                report["checks"]["faq_retriever"] = False
                report["checks"]["faq_retriever_error"] = str(e)
            try:
                from src.llm.client import health_check
                report["llm"] = health_check(self._llm_config)
                report["checks"]["llm_reachable"] = bool(report["llm"].get("ok"))
            except Exception as e:
                report["llm"] = {"ok": False, "detail": str(e)}
                report["checks"]["llm_reachable"] = False
            report["ok"] = bool(
                report["checks"].get("db_exists")
                and report["checks"].get("required_tables", True)
                and report["checks"].get("faq_retriever", False)
            )
        except Exception as e:  # pragma: no cover
            report["ok"] = False
            report["error"] = str(e)
        return report


# --------------------------------------------------------------------------- #
# CLI helper
# --------------------------------------------------------------------------- #

def _kb_version_for(db_path: Optional[str]) -> str:
    """Cheap KB version string (table counts) for a db path.  Never raises."""
    try:
        if not db_path or not os.path.exists(db_path):
            return "unknown"
        conn = sqlite3.connect(db_path)
        try:
            parts = []
            for t in ("kb_entries", "faq_intents", "faq_utterances"):
                try:
                    n = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    parts.append(f"{t}={n}")
                except Exception:
                    pass
            return "|".join(parts) or "unknown"
        finally:
            conn.close()
    except Exception:
        return "unknown"


def _print_result(res: RouterResult) -> None:
    print(f"route: {res.route}")
    print(f"insurance_type: {res.insurance_type!r} (error={res.insurance_error!r})")
    print(f"confidence: {res.confidence:.3f}")
    print(f"degraded_fallback: {res.degraded_fallback} reason={res.degraded_reason!r}")
    print(f"llm_invoked: {res.llm_invoked}  pending_logged: {res.pending_logged}")
    if res.sub_query_confidences:
        print(f"sub_query_confidences: {res.sub_query_confidences} (min={res.min_sub_confidence:.3f})")
    if res.sub_confidence_gate:
        print("sub_confidence_gate: TRUE (min(sub) below threshold -> escalation)")
    if res.cross_insurance_mismatch or res.insurance_mismatch_warning:
        print(f"cross_insurance_mismatch: {res.cross_insurance_mismatch}")
    if res.insurance_mismatch_warning:
        print(f"insurance_mismatch_warning: {res.insurance_mismatch_warning}")
    if res.escalation_reason:
        print(f"escalation_reason: {res.escalation_reason}")
    print(f"answer_text:\n{res.answer_text}")
    for s in res.sources:
        print(f"  source: {s}")


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Medario query router CLI")
    parser.add_argument("--db", default="data/processed/kb.sqlite")
    parser.add_argument("--query", default=None, help="query text (omit with --readiness)")
    parser.add_argument("--insurance-chip", default=None, choices=list(INSURANCE_CHIPS.keys()))
    parser.add_argument("--insurance", default=None, help="raw insurance string")
    parser.add_argument("--no-llm", action="store_true", help="pure deterministic routing")
    parser.add_argument("--readiness", action="store_true",
                        help="print a readiness/health report and exit (no query needed)")
    args = parser.parse_args(argv)

    router = QueryRouter(args.db, log_pending=True)

    if args.readiness:
        import json as _json
        rep = router.readiness_check()
        print(_json.dumps(rep, ensure_ascii=False, indent=2, default=str))
        return 0 if rep["ok"] else 1

    if not args.query:
        parser.error("--query is required unless --readiness is used")

    res = router.route(
        args.query,
        insurance_chip=args.insurance_chip,
        insurance_query=args.insurance,
        allow_llm=not args.no_llm,
    )
    _print_result(res)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())