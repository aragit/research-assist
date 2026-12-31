"""Phase 2: load calibration thresholds from config/thresholds.yaml.

Per-retrieval_mode slots (hybrid_reranked / dense_bm25 / bm25_only) plus the
Path A two-band fuzzy thresholds.  If the YAML is missing or unreadable we fall
back to the former magic constants (kept here as module defaults) so behavior
is unchanged during transition.

Usage:
    from config.thresholds import load_thresholds, thresholds_for
    t = load_thresholds()               # singleton-ish, cached
    mode = t.for_mode("hybrid_reranked")
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional

import yaml

DEFAULTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "thresholds.yaml",
)


# Former magic constants (kept as fallbacks for continuity).
_FALLBACK_CONF_THRESHOLD = 0.60
_FALLBACK_KB_FUZZY_THRESHOLD = 75
_FALLBACK_FAQ_MARGIN = 0.20
_FALLBACK_FAQ_HIGH_CONF = 0.88
_FALLBACK_FAQ_MARGIN_ACCEPT = 0.66


@dataclass
class RerankConfig:
    enabled: bool = False
    top_n: int = 10
    on_budget_breach: str = "degrade"


@dataclass
class ModeThresholds:
    name: str
    conf_threshold: float
    faq_margin: float
    faq_high_conf: float
    faq_margin_accept: float
    calibration: Optional[dict] = None
    rerank: RerankConfig = field(default_factory=RerankConfig)


@dataclass
class Thresholds:
    conf_threshold: float = _FALLBACK_CONF_THRESHOLD
    kb_low_fuzzy: int = 60
    kb_high_fuzzy: int = 80
    glossary_expansion_enabled: bool = True
    glossary_max_terms: int = 8
    modes: Dict[str, ModeThresholds] = field(default_factory=dict)

    def for_mode(self, name: str) -> ModeThresholds:
        return self.modes.get(name) or self.modes.get("dense_bm25") or ModeThresholds(
            name=name,
            conf_threshold=self.conf_threshold,
            faq_margin=_FALLBACK_FAQ_MARGIN,
            faq_high_conf=_FALLBACK_FAQ_HIGH_CONF,
            faq_margin_accept=_FALLBACK_FAQ_MARGIN_ACCEPT,
        )


_cached: Optional[Thresholds] = None


def load_thresholds(path: Optional[str] = None, *, use_cache: bool = True) -> Thresholds:
    global _cached
    if use_cache and _cached is not None:
        return _cached
    path = path or DEFAULTS_PATH
    t = Thresholds()
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception:
        # Fall back to defaults (no YAML).
        _cached = t
        return t

    d = raw.get("defaults") or {}
    t.conf_threshold = float(d.get("conf_threshold", t.conf_threshold))

    kb = raw.get("kb") or {}
    t.kb_low_fuzzy = int(kb.get("low_fuzzy", t.kb_low_fuzzy))
    t.kb_high_fuzzy = int(kb.get("high_fuzzy", t.kb_high_fuzzy))

    g = raw.get("glossary_expansion") or {}
    t.glossary_expansion_enabled = bool(g.get("enabled", t.glossary_expansion_enabled))
    t.glossary_max_terms = int(g.get("max_terms", t.glossary_max_terms))

    for name, m in (raw.get("retrieval_modes") or {}).items():
        t.modes[name] = ModeThresholds(
            name=name,
            conf_threshold=float(m.get("conf_threshold", t.conf_threshold)),
            faq_margin=float(m.get("faq_margin", _FALLBACK_FAQ_MARGIN)),
            faq_high_conf=float(m.get("faq_high_conf", _FALLBACK_FAQ_HIGH_CONF)),
            faq_margin_accept=float(m.get("faq_margin_accept", _FALLBACK_FAQ_MARGIN_ACCEPT)),
            calibration=m.get("calibration"),
            rerank=RerankConfig(
                enabled=bool((m.get("rerank") or {}).get("enabled", False)),
                top_n=int((m.get("rerank") or {}).get("top_n", 10)),
                on_budget_breach=(m.get("rerank") or {}).get("on_budget_breach", "degrade"),
            ),
        )

    _cached = t
    return t


def reset_thresholds_cache() -> None:
    """Clear the cached thresholds (useful after edits / in tests)."""
    global _cached
    _cached = None