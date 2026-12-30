"""Deterministic regex grounding gate (L5 post-validator).

Every code / dash-range / URL that appears in a generated or templated answer
must be grounded verbatim in the retrieved source(s).  This module extracts
those tokens with regexes and hard-fails (reports violations) when any token
is not found in the allowed source text.

It never invents content and never rewrites the answer -- it only REPORTS
violations so the caller can escalate or reject.  Designed to run in CI/pytest
on every PR (spec 05 "Deterministic Safety Gate").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence

# Iranian drug / lab / imaging codes: 5-6 digits, optionally a suffix letter
# (e.g. "800200 s", "48800").
_CODE_RE = re.compile(r"\b(\d{5,6})\s?([A-Za-z])?\b")

# Dash ranges: "52294-08170" (optionally with a trailing suffix letter).
_RANGE_RE = re.compile(r"\b(\d{4,6})\s*-\s*(\d{4,6})\s?([A-Za-z])?\b")

# URLs: http(s)://... or www....
_URL_RE = re.compile(r"https?://[^\s\)\]\}、,]+|www\.[^\s\)\]\}、,]+", re.I)


@dataclass
class Violation:
    kind: str  # "code" | "range" | "url"
    token: str
    reason: str


@dataclass
class GroundingResult:
    ok: bool
    violations: List[Violation] = field(default_factory=list)
    grounded_codes: List[str] = field(default_factory=list)
    grounded_ranges: List[str] = field(default_factory=list)
    grounded_urls: List[str] = field(default_factory=list)


def _normalize(s: str) -> str:
    """Collapse whitespace so newline-split sources match single-line answers."""
    return re.sub(r"\s+", " ", s or "").strip()


def _squash(s: str) -> str:
    """Remove all whitespace so '800200 s' matches '800200s'."""
    return re.sub(r"\s+", "", s or "")


def _dedup(seq: Sequence[str]) -> List[str]:
    seen: set[str] = set()
    return [x for x in seq if not (x in seen or seen.add(x))]


def extract_codes(answer: str) -> List[str]:
    """Code-like tokens (5-6 digits + optional suffix), de-duplicated."""
    if not answer:
        return []
    toks = [f"{m.group(1)}{(m.group(2) or '').lower()}" for m in _CODE_RE.finditer(answer)]
    return _dedup(toks)


def extract_ranges(answer: str) -> List[str]:
    """Dash-range tokens (with optional suffix), de-duplicated."""
    if not answer:
        return []
    toks = [
        f"{m.group(1)}-{m.group(2)}{(m.group(3) or '').lower()}"
        for m in _RANGE_RE.finditer(answer)
    ]
    return _dedup(toks)


def extract_urls(answer: str) -> List[str]:
    if not answer:
        return []
    return _dedup(u.rstrip(").,;") for u in _URL_RE.findall(answer))


def _in_sources(token: str, sources_norm: str, sources_squashed: str) -> bool:
    """Verbatim containment, whitespace-tolerant for codes/ranges."""
    return (_normalize(token) in sources_norm) or (_squash(token) in sources_squashed)


def validate_grounding(
    answer: str,
    sources: Iterable[str],
    *,
    check_codes: bool = True,
    check_ranges: bool = True,
    check_urls: bool = True,
) -> GroundingResult:
    """Check that every code/range/URL in ``answer`` appears in ``sources``.

    ``sources`` is the retrieved text (a single string or iterable of source
    strings).  Returns a :class:`GroundingResult`; ``ok`` is False when any
    token is ungrounded.  Empty answer with empty sources is trivially ok.
    """
    srcs = [s for s in sources if s]
    result = GroundingResult(ok=True)
    if not answer:
        return result
    if not srcs:
        # No source to ground against: any extracted token is ungrounded.
        if check_codes:
            for c in extract_codes(answer):
                result.violations.append(Violation("code", c, "no retrieved source to ground against"))
                result.ok = False
        if check_ranges:
            for r in extract_ranges(answer):
                result.violations.append(Violation("range", r, "no retrieved source to ground against"))
                result.ok = False
        if check_urls:
            for u in extract_urls(answer):
                result.violations.append(Violation("url", u, "no retrieved source to ground against"))
                result.ok = False
        return result

    sources_norm = _normalize(" ".join(srcs))
    sources_squashed = _squash(" ".join(srcs))
    range_tokens = extract_ranges(answer) if check_ranges else []

    # Codes: skip digits that are part of a dash range (the range check covers them).
    range_digit_tokens = {t for r in range_tokens for t in re.split(r"-\s?", r)}
    if check_codes:
        for c in extract_codes(answer):
            # Skip if this code is one side of a reported range token.
            if any(c == rt or c in rt for rt in range_tokens) or c in range_digit_tokens:
                continue
            if _in_sources(c, sources_norm, sources_squashed):
                result.grounded_codes.append(c)
            else:
                result.ok = False
                result.violations.append(Violation("code", c, "code not found verbatim in retrieved sources"))

    if check_ranges:
        for r in range_tokens:
            if _in_sources(r, sources_norm, sources_squashed):
                result.grounded_ranges.append(r)
            else:
                result.ok = False
                result.violations.append(Violation("range", r, "dash range not found verbatim in retrieved sources"))

    if check_urls:
        for u in extract_urls(answer):
            # Tolerate query-string truncation differences by comparing full URL.
            if _normalize(u) in sources_norm or _squash(u) in sources_squashed:
                result.grounded_urls.append(u)
            else:
                result.ok = False
                result.violations.append(Violation("url", u, "URL not found verbatim in retrieved sources"))

    return result


class GroundingError(ValueError):
    def __init__(self, violations: Sequence[Violation]):
        self.violations = list(violations)
        super().__init__(
            "ungrounded tokens: " + "; ".join(f"{v.kind}:{v.token}" for v in self.violations)
        )


def assert_grounded(answer: str, sources: Iterable[str]) -> GroundingResult:
    """Return the result or raise :class:`GroundingError` (for CI)."""
    res = validate_grounding(answer, sources)
    if not res.ok:
        raise GroundingError(res.violations)
    return res