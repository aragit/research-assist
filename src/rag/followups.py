#!/usr/bin/env python3
"""Follow-up pattern resolution for multi-turn Medario queries.

Handles pragmatic follow-ups that carry an explicit insurance switch or a
reference to the previous topic, plus compound queries that bundle an item
request with an operational question.

Patterns handled
----------------
* ``"same for <insurance>"`` / ``"برای <insurance> چی؟"`` / ``"for <insurance>"``
  -> switch the insurance slot to ``<insurance>`` while keeping the prior topic.
* ``"for تامین"`` / ``"برای سلامت"`` / ``"for social security"`` etc.
  -> resolve the insurance token to a canonical insurance value.
* ``"also check my login / password / SIAM"`` / Persian equivalents
  -> append an operational sub-intent (login/password reset) to the current
     item request so the router can answer both parts (or escalate the
     unanswerable part).
* Compound detection: a message containing both an item/KB keyword and an
  operational keyword (login/password/SIAM/register) is flagged compound so
  the router can answer the answerable part and escalate the rest.

All functions are deterministic and read-only; they return a structured plan
consumed by the router.  No codes/search strings are invented.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# --------------------------------------------------------------------------- #
# Routing rules: loaded from config/routing_rules.yaml (Phase 3 task 1).
#
# The import is LAZY (resolved inside _load_rules) to avoid an import cycle:
# config/routing_rules.py is the YAML loader and must not import src.rag.* at
# module scope, while this module resolves the loader on first use.  The
# module-level constants below are populated from the YAML (with the hardcoded
# values as fallback) so the lists remain importable/constants while their
# authoritative source is the YAML.
# --------------------------------------------------------------------------- #

def _load_rules():
    """Return cached RoutingRules, resolving the loader lazily.

    Resolved on first call (not at import) so importing this module never
    triggers config.routing_rules -> src.rag.* (which would be circular).
    """
    global _rules_cache
    if _rules_cache is None:
        try:
            from config.routing_rules import load_routing_rules  # local/lazy import
            _rules_cache = load_routing_rules()
        except Exception:
            _rules_cache = False  # sentinel: use hardcoded fallbacks
    return _rules_cache if _rules_cache is not False else None


_rules_cache = None

# Hardcoded fallbacks (used only when the YAML is unreadable).
_FALLBACK_INSURANCE_TOKENS = {
    "بیمه تامین اجتماعی": ["تامین", "social security", "tamin", "tmn"],
    "بیمه سلامت": ["سلامت", "health", "salamat", "smlt"],
    "نیروهای مسلح": ["مسلح", "military", "armed", "nirui"],
}
_FALLBACK_OPERATIONAL_KEYWORDS = [
    "login", "log in", "sign in", "password", "pass word", "رمز", "رمز عبور",
    "سین", "siem", "siam", "سیام", "ثبت نام", "register", "reset", "بازیابی",
    "احراز هویت", "authentication", "ویژه", "connection",
    "متصل", "اتصال", "واسطه",
]
_FALLBACK_ITEM_KEYWORDS = [
    "novorapid", "sodium chloride", "ringer", "mri", "sonograph", "ointment",
    "dextrose", "prostat", "انسولین", "نوورپید", "سونوگرافی", "ام آر", "پماد",
    "سرم", "رینگر", "کد", "شماره", "قیمت",
]

def _rules() -> Optional[Any]:
    """Resolved RoutingRules (lazy) or None if the YAML/fallback is unavailable."""
    return _load_rules()


def _rules_or(attr: str, fallback: Any) -> Any:
    r = _load_rules()
    return getattr(r, attr, fallback) if r is not None else fallback


def _reset_rules_cache() -> None:
    """Reset the lazy rules cache (for tests / after YAML edits)."""
    global _rules_cache
    _rules_cache = None


# Canonical insurance values -> tokens that indicate a switch to them.
# Loaded from YAML on first use; falls back to the hardcoded map.
INSURANCE_TOKENS: Dict[str, List[str]] = dict(
    _rules_or("insurance_tokens", _FALLBACK_INSURANCE_TOKENS)
)

# Operational sub-intent keywords (login / password / SIAM / register / reset).
OPERATIONAL_KEYWORDS: List[str] = list(
    _rules_or("operational_keywords", _FALLBACK_OPERATIONAL_KEYWORDS)
)

# Item/KB keywords (drug / exam / code lookups).
ITEM_KEYWORDS: List[str] = list(
    _rules_or("item_keywords", _FALLBACK_ITEM_KEYWORDS)
)

# Ambiguous typo/near-miss tokens per insurance slot (e.g. "لحح" for the
# Persian "ح" in "نیروهای مسلح", "nirui" transliteration typo).  Loaded from
# YAML under typo_aliases.insurance_slot.
TYPO_ALIASES: Dict[str, List[str]] = dict(
    _rules_or("typo_aliases", {})
)


def load_routing_rules():
    """Public accessor: returns the lazy RoutingRules (or None).

    Exposed on this module so callers/tests can verify the wiring without
    importing config.routing_rules directly (which would reintroduce the cycle).
    """
    return _load_rules()


def resolve_insurance_token(token: str) -> Optional[str]:
    """Map a raw token (incl. typo aliases like "لحح"/"nirui") to a canonical
    insurance value, or None when unknown."""
    r = _load_rules()
    if r is not None:
        return r.resolve_insurance_slot(token)
    low = (token or "").lower()
    for canonical, tokens in INSURANCE_TOKENS.items():
        if low == str(canonical).lower():
            return canonical
        for t in tokens:
            if low == str(t).lower():
                return canonical
    return None


@dataclass
class FollowUpPlan:
    """Resolved intent for the current message.

    Attributes
    ----------
    insurance_override: canonical insurance value if the message switches it
        (or None if not specified / should inherit from session).
    carry_over_topic: bool - the message references the prior topic ("same",
        "چی؟" after a topic) so the router should use the prior item hint.
    operational: bool - the message asks an operational question (login/pw/SIAM).
    compound: bool - both an item request and an operational question.
    additional_query: an extra query string to run alongside the main one
        (for compound "also check my login" style).
    notes: human-readable explanation (for debugging/metadata).
    """

    insurance_override: Optional[str] = None
    carry_over_topic: bool = False
    carry_query: Optional[str] = None  # query to actually run (prior topic + current)
    operational: bool = False
    compound: bool = False
    additional_query: Optional[str] = None
    notes: List[str] = field(default_factory=list)


def _insurance_from_text(text: str) -> Optional[str]:
    low = text.lower()
    # Longest-match first to prefer "تامین اجتماعی" over "سلامت".
    for canonical, tokens in sorted(
        INSURANCE_TOKENS.items(), key=lambda kv: -min(len(str(t)) for t in kv[1])
    ):
        for tok in tokens:
            if str(tok) in low:
                return canonical
    # typo aliases (e.g. "لحح" / "nirui" for military)
    for canonical, typos in TYPO_ALIASES.items():
        for t in typos:
            if str(t).lower() == low or str(t).lower() in low:
                # Whole-token or contained (with word-ish boundary) match.
                if str(t).lower() == low or re.search(rf"(?<![\w]){re.escape(str(t).lower())}(?![\w])", low):
                    return canonical
    return None


def _has_any(text: str, keywords: List[str]) -> bool:
    low = text.lower()
    return any(k in low for k in keywords)


def resolve_followup(
    query: str,
    session_slots: Optional[Dict[str, Any]] = None,
    prior_topic: Optional[str] = None,
) -> FollowUpPlan:
    """Resolve a (possibly follow-up / compound) query into a plan.

    Parameters
    ----------
    query: the current user message.
    session_slots: the session's slots dict (may include insurance_type /
        item_name).  Used to detect "same"/"continue" references.
    prior_topic: a short description of the prior item (e.g. "novorapid") that
        "same"/"چی؟" should refer to.  Optional.
    """
    plan = FollowUpPlan()
    q = str(query or "")
    low = q.lower()

    # Explicit insurance switch: "same for X", "for X", "برای X".
    # Detect if the message both references the prior topic AND names an insurance.
    named_insurance = _insurance_from_text(q)
    # "same for X" / "for X" / "برای X چی؟"
    same_for = bool(re.search(r"\b(same|همین|همون|برای|for)\b", low)) and named_insurance is not None
    # Bare "for X" / "برای X" without "same"
    bare_switch = named_insurance is not None and (
        bool(re.search(r"\b(for|برای)\b", low)) or "چی" in low or "چی؟" in low
    )

    if named_insurance is not None and (same_for or bare_switch):
        plan.insurance_override = named_insurance
        plan.notes.append(f"insurance switch to {named_insurance}")
        # If it also references the prior topic, carry it over.
        if prior_topic and re.search(r"\b(same|همین|همون|مگه|پس)\b", low):
            plan.carry_over_topic = True
            plan.notes.append("carry over prior topic")
        elif prior_topic and not _has_any(q, ITEM_KEYWORDS):
            # Bare "for X what?" / "for X" with a prior item in session but
            # no new item word: carry the prior item and switch insurance
            # (e.g. "برای سلامت چی؟" after asking about novorapid).
            plan.carry_over_topic = True
            # Carry the prior item only (drop the vague "for X what?" suffix);
            # the new insurance is applied via insurance_override below.
            plan.carry_query = prior_topic.strip()
            plan.notes.append("carry prior topic on insurance switch")
        elif not prior_topic:
            # A fresh insurance-scoped request; treat the message itself as the
            # topic unless it's clearly a follow-up ("چی؟" with no item word).
            if not _has_any(q, ITEM_KEYWORDS) and re.search(r"\b(چی|چی؟|شهودی|همان)\b", low):
                plan.carry_over_topic = True
                plan.notes.append("follow-up referencing prior topic")

    # Operational question (login/password/SIAM/register).
    if _has_any(q, OPERATIONAL_KEYWORDS):
        plan.operational = True
        plan.notes.append("operational sub-intent")

    # Compound: item request AND operational question.
    if _has_any(q, ITEM_KEYWORDS) and plan.operational:
        plan.compound = True
        plan.notes.append("compound item+operational")
        # Build an additional operational query from the message (strip the
        # item-ish part) - best effort: use the whole message as the extra
        # query; the router will run it separately and merge answers.
        plan.additional_query = q

    # Standalone operational (not compound) is still flagged so the router can
    # prioritize the operational FAQ (login/password).
    if plan.operational and not plan.compound:
        plan.notes.append("standalone operational")

    # Vague carry-over follow-up: the message references the prior topic with
    # little/no content (e.g. "هم اون رو", "اون هم", "راهنمایی بفرمایید",
    # "شونو") AND we have a prior_topic.  Build a carry query that appends the
    # prior topic so retrieval can match.  We EXCLUDE messages with substantive
    # content (dose/count/verb requests like "دوز", "چقدر", "بگو", "چطور") so
    # a new question phrased with "اون رو" is not wrongly treated as a follow-up.
    if not plan.insurance_override and not plan.operational and prior_topic:
        vague = bool(re.search(
            r"\b(هم اون|اون رو|اون هم|همان|شونو|راهنمایی بفرمایید|راهنما|بده معلومات|چیه|چی است|دوباره)\b", low))
        # Substantive-content words that indicate a NEW question, not a vague
        # carry-over (even if it contains "اون رو").
        content_words = r"\b(دوز|چقدر|چند|بگو|بیان|چطور|چگونه|روش|طریق|معنی|تعریف|مقدار|amount|dose|how|what|tell|explain)\b"
        has_content = bool(re.search(content_words, low))
        if vague and not _has_any(q, ITEM_KEYWORDS) and not has_content and len(q) <= 60:
            plan.carry_over_topic = True
            plan.carry_query = f"{prior_topic} {q}".strip()
            plan.notes.append("vague carry-over follow-up")

    return plan


# Persian/transliterated drug & exam terms -> Latin KB keywords.
# These are ALIASES for terms that exist in the KB (Latin); they are used to
# expand a query before lookup so Persian phrasings still match.  No codes or
# search strings are invented - only surface/rename existing KB keywords.
TERM_ALIASES = {
    "novorapid": ["نوورپید", "نوور پید", "انسولین نوورپید", "انسولین"],
    "sodium chloride": ["سدیم کلراید", "سرم", "سرم سدیم"],
    "ringer": ["رینگر", "ringers", "رینجر"],
    "mri": ["ام آر", "امآر", "انموآر", "تصویربرداری"],
    "sonography": ["سونوگرافی", "سونوگراف", "سونو"],
    "ointment": ["پماد"],
    "dextrose": ["دکستروز", "گلکوز"],
    "prostate": ["پروستات", "پروست"],
    # FAQ-term aliases (English -> Persian FAQ keywords) so English queries
    # like "SIAM", "tracking", "connection status" match Persian intent text.
    "siem": ["سیام", "سینام", "شناسه سیام", "SIAM"],
    "siam": ["سیام", "سینام", "شناسه سیام"],
    "tracking": ["پیگیری", "کد پیگیری", "راه ومار", "tracking"],
    "track": ["پیگیری", "کد پیگیری"],
    "connection": ["متصل", "اتصال", "واسطه", "اینترنت", "connection"],
    "connect": ["متصل", "اتصال"],
    "login": ["ورود", "ورود به سیستم", "login"],
    "password": ["رمز عبور", "رمز", "password"],
    "armed forces code": ["کد نیروهای مسلح", "کد مرکز"],
    # phone / change-phone / imaging Persian terms (FAQ + KB)
    "phone": ["همراه", "شماره همراه", "تلفن همراه"],
    "change phone": ["عوض کنم", "تغییر", "تغییر کنم", "ویرایش شماره"],
    "sonography": ["سونوگرافی", "سونوگراف", "سونوگرافی لگن", "سونوگرافی حاملگی", "سونوگرافی کمر", "سونو"],
}


def _parse_glossary_term(term: str) -> Optional[Tuple[str, str]]:
    """Parse a glossary term of the form "EN ... یعنی FA" / "EN یا X یعنی FA"
    into an (english, persian) synonym pair.  Returns None if not parseable.

    Handles the observed formats: "ointment یعنی پماد",
    "Ointment یا oint یعنی پماد", "لومبوساکرال یعنی کمر...".
    """
    if not term:
        return None
    t = str(term)
    # Split on the Persian "meaning" marker.
    m = re.split(r"\s+yعنی\s+|\s+یعنی\s+", t, maxsplit=1)
    if len(m) != 2:
        return None
    head, tail = m[0].strip(), m[1].strip()
    if not head or not tail:
        return None
    # Take the first English token(s) from head and first Persian token from tail.
    # "EN یا X یعنی FA": head may contain "EN یا X"; keep the Latin lead.
    en_match = re.search(r"[A-Za-z][A-Za-z0-9\-/\.]*", head)
    if not en_match:
        return None
    en = en_match.group(0)
    # Persian lead from tail (strip trailing parenthetical / extra)
    fa_match = re.search(r"[\u0600-\u06FF]+", tail)
    if not fa_match:
        return None
    fa = fa_match.group(0)
    if en.lower() == fa.lower():
        return None
    return (en.lower(), fa)


def load_glossary_synonyms(db_path: Optional[str]) -> List[Tuple[str, str]]:
    """Load (english, persian) synonym pairs from the glossary_terms table.

    Returns an empty list if the DB/path is unavailable or the table is empty.
    Terms are parsed with :func:`_parse_glossary_term` (EN<->FA "یعنی" pairs).
    """
    if not db_path or not os.path.exists(db_path):
        return []
    pairs: List[Tuple[str, str]] = []
    try:
        import sqlite3

        conn = sqlite3.connect(db_path)
        try:
            cur = conn.execute("SELECT term FROM glossary_terms")
            for (term,) in cur.fetchall():
                parsed = _parse_glossary_term(term)
                if parsed:
                    pairs.append(parsed)
        finally:
            conn.close()
    except Exception:
        return []
    # de-dup preserve order
    seen = set()
    out = []
    for en, fa in pairs:
        key = (en, fa)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def expand_query_aliases(
    query: str,
    glossary_synonyms: Optional[List[Tuple[str, str]]] = None,
    max_terms: int = 8,
) -> str:
    """Expand query terms with bilingual aliases (hardcoded + glossary).

    Handles both directions:
      * Persian/transliterated term in query -> append the Latin KB keyword
        (e.g. "انسولین نوورپید" -> + "novorapid").
      * Latin term in query -> append the Persian KB forms (e.g. "sonography"
        -> + "سونوگرافی ...").

    When ``glossary_synonyms`` is provided (loaded from the glossary_terms
    table), EN<->FA glossary pairs are also applied in both directions so
    glossary synonyms drive expansion (Phase 2 task 4).

    Returns the original query if no alias matches.  Only surfaces/renames
    existing KB terms; no codes or search strings are invented.
    """
    if not query:
        return query
    low = query.lower()
    latin_expansions = []  # Persian-in-query -> add Latin keyword
    persian_expansions = []  # Latin-in-query -> add Persian KB forms
    for latin, persian_forms in TERM_ALIASES.items():
        # Direction 1: query contains a Persian form -> add the Latin keyword
        for form in persian_forms:
            if form.lower() in low and latin not in latin_expansions:
                latin_expansions.append(latin)
                break
        # Direction 2: query IS/contain the Latin key -> add Persian forms
        if latin.lower() in low:
            for form in persian_forms:
                if form.lower() not in persian_expansions:
                    persian_expansions.append(form)
    # Glossary EN<->FA synonyms (both directions)
    if glossary_synonyms:
        for en, fa in glossary_synonyms[:max_terms]:
            if en in low and fa not in persian_expansions:
                persian_expansions.append(fa)
            if fa in low and en not in latin_expansions:
                latin_expansions.append(en)
    extras = latin_expansions + persian_expansions
    if not extras:
        return query
    # Append alias tokens so the fuzzy lookup can match either language.
    return query + " " + " ".join(extras)


def query_variants(
    query: str,
    glossary_synonyms: Optional[List[Tuple[str, str]]] = None,
    max_terms: int = 8,
) -> List[str]:
    """Return a list of query variants to try: original, alias-expanded, and
    alias-only (Latin keywords).  The router tries these in order and uses the
    best retrieval result, so a long Persian phrasing with a matched Latin drug
    keyword still resolves.  When ``glossary_synonyms`` (from glossary_terms) is
    provided, EN<->FA glossary synonyms also drive expansion.
    """
    expanded = expand_query_aliases(query, glossary_synonyms, max_terms=max_terms)
    variants: List[str] = [query]
    if expanded != query:
        variants.append(expanded)
        # Alias-only variant: just the Latin keywords (hardcoded + glossary EN).
        low = query.lower()
        aliases = []
        for latin, persian_forms in TERM_ALIASES.items():
            if any(f.lower() in low for f in persian_forms):
                if latin not in aliases:
                    aliases.append(latin)
        if glossary_synonyms:
            for en, fa in glossary_synonyms[:max_terms]:
                if en in low and en not in aliases:
                    aliases.append(en)
        if aliases:
            variants.append(" ".join(aliases))
    # de-dup while preserving order
    seen = set()
    out = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def split_compound(query: str) -> Dict[str, Optional[str]]:
    """Split a compound query into an item part and an operational part.

    Best-effort heuristic; the router uses this to run two retrievals and
    merge answers (answering the answerable part, escalating the rest).
    """
    q = str(query or "")
    # If there's a clear separator (also/و هم/و/+) split; otherwise treat whole.
    sep = re.search(r"\b(also|and|و\s+هم|و)\b|[.;،]", q, re.IGNORECASE)
    if sep:
        left, right = q[: sep.start()], q[sep.end() :]
        # Assign parts based on keywords.
        item_part = left if _has_any(left, ITEM_KEYWORDS) else (right if _has_any(right, ITEM_KEYWORDS) else q)
        op_part = left if _has_any(left, OPERATIONAL_KEYWORDS) else (right if _has_any(right, OPERATIONAL_KEYWORDS) else None)
        if op_part is None and _has_any(q, OPERATIONAL_KEYWORDS):
            # No separator matched; try to find the operational clause.
            op_part = q
        return {"item_part": item_part if item_part != q else None, "op_part": op_part}
    return {"item_part": None, "op_part": None}