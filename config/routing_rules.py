#!/usr/bin/env python3
"""Load routing keyword / typo rules from config/routing_rules.yaml.

The YAML is the single source of truth for the deterministic keyword lists used
by :mod:`src.rag.followups` (Phase 3 task 1).  When the file is missing or
unreadable we fall back to the hardcoded lists defined in
:mod:`src.rag.followups`, so behavior is unchanged.

Public API::

    rules = load_routing_rules()            # singleton, cached
    rules.insurance_tokens                  # dict[canonical, list[tokens]]
    rules.operational_keywords              # list[str]
    rules.item_keywords                     # list[str]
    rules.typo_aliases                      # dict[canonical, list[typo]]

Deterministic and read-only; no codes/search strings are invented here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import yaml

# NOTE: Phase 3 task 1 -- this module must NOT import src.rag.* at module load.
# Doing so created an import cycle with src/rag/followups.py (which imports this
# module for the YAML-backed keyword lists).  The hardcoded fallback lists used
# to live here as *imported constants* from src.rag.followups; they are now
# duplicated locally so config/routing_rules.py has zero src.rag.* imports.

# Hardcoded fallbacks (used only when the YAML is unreadable).  These mirror
# src/rag/followups.py; they exist here so the loader can still work standalone.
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
_FALLBACK_TYPO_ALIASES = {"نیروهای مسلح": ["لحح", "nirui"]}

# Default location relative to this package's repo root.
DEFAULT_RULES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "routing_rules.yaml",
)


@dataclass
class RoutingRules:
    """Loaded routing keyword rules (mirrors the YAML)."""

    version: int = 3
    insurance_tokens: Dict[str, List[str]] = field(default_factory=dict)
    operational_keywords: List[str] = field(default_factory=list)
    item_keywords: List[str] = field(default_factory=list)
    typo_aliases: Dict[str, List[str]] = field(default_factory=dict)
    compound_require_both: bool = True
    source_path: str = ""

    def resolve_insurance_slot(self, token: str) -> Optional[str]:
        """Return the canonical insurance value for a raw token, or None.

        Checks the typo aliases first (e.g. "لحح" / "nirui" -> military), then
        the canonical insurance token map.
        """
        low = (token or "").lower()
        if not low:
            return None
        for canonical, typos in self.typo_aliases.items():
            for t in typos:
                if low == str(t).lower():
                    return canonical
        for canonical, tokens in self.insurance_tokens.items():
            if low == str(canonical).lower():
                return canonical
            for t in tokens:
                if low == str(t).lower():
                    return canonical
        return None


_cached: Optional[RoutingRules] = None


def load_routing_rules(path: Optional[str] = None, *, use_cache: bool = True) -> RoutingRules:
    """Load routing rules from YAML (cached by default)."""
    global _cached
    if use_cache and _cached is not None:
        return _cached
    path = path or DEFAULT_RULES_PATH
    rules = RoutingRules()
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception:
        # Fallback: hardcoded lists (unchanged behavior).
        rules.insurance_tokens = dict(_FALLBACK_INSURANCE_TOKENS)
        rules.operational_keywords = list(_FALLBACK_OPERATIONAL_KEYWORDS)
        rules.item_keywords = list(_FALLBACK_ITEM_KEYWORDS)
        rules.typo_aliases = dict(_FALLBACK_TYPO_ALIASES)
        rules.source_path = "fallback:hardcoded"
        _cached = rules
        return rules

    rules.version = int(raw.get("version", rules.version))
    rules.insurance_tokens = {
        str(k): [str(t) for t in (v or [])]
        for k, v in (raw.get("insurance_tokens") or {}).items()
    }
    # Ensure every canonical insurance value has a token list (defaults for
    # any canonical not present in the YAML).
    for canonical, tokens in _FALLBACK_INSURANCE_TOKENS.items():
        rules.insurance_tokens.setdefault(canonical, [str(t) for t in tokens])
    rules.operational_keywords = [str(k) for k in (raw.get("operational_keywords") or _FALLBACK_OPERATIONAL_KEYWORDS)]
    rules.item_keywords = [str(k) for k in (raw.get("item_keywords") or _FALLBACK_ITEM_KEYWORDS)]
    raw_typos = (raw.get("typo_aliases") or {}).get("insurance_slot") or {}
    if not raw_typos and isinstance(raw.get("typo_aliases"), dict):
        # Tolerate a flat "typo_aliases: {canonical: [typos]}" mapping.
        raw_typos = raw.get("typo_aliases") or {}
    rules.typo_aliases = {
        str(k): [str(t) for t in (v or [])]
        for k, v in raw_typos.items()
    } or dict(_FALLBACK_TYPO_ALIASES)
    comp = raw.get("compound") or {}
    rules.compound_require_both = bool(comp.get("require_both", True))
    rules.source_path = path
    _cached = rules
    return rules


def reset_routing_rules_cache() -> None:
    """Clear the cached rules (useful after edits / in tests)."""
    global _cached
    _cached = None