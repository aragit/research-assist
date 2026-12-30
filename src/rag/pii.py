"""PII redaction with an allowlist for official contacts and URLs.

Extends :func:`hitl.strip_pii` so that:

* Official / organizational contact numbers (e.g. the Salamat support line
  ``1666``) and trusted portal URLs are PRESERVED, while patient phones,
  national IDs, emails and other long digit runs are still redacted.
* Redaction never invents or alters content: it only replaces matches with a
  neutral placeholder (or keeps an allowlisted token verbatim).

The allowlist is intentionally explicit and conservative -- only tokens we
have verified are organizational/portal contacts are kept.  Anything not
allowlisted is redacted by the underlying :func:`hitl.strip_pii`.
"""

from __future__ import annotations

import re
from typing import Optional

from src.rag import hitl

# --------------------------------------------------------------------------- #
# Allowlist: verified official contacts / short org codes kept verbatim.
# These are organizational support lines, not personal data.
# --------------------------------------------------------------------------- #
ORG_CONTACT_ALLOWLIST: frozenset[str] = frozenset({
    # Salamat (بیمه سلامت) support line referenced in the FAQ.
    "1666",
})

# Trusted portal / documentation domains allowed to appear verbatim.
ALLOWED_URL_DOMAINS: frozenset[str] = frozenset({
    "eservices.ihio.gov.ir",
    "esakhad.esata.ir",
    "es.tamin.ir",
    "tamin.ir",
    "salamat.ir",
    "gov.ir",
})

# URLs (http/https or www).
_URL_MARKER = re.compile(r"https?://[^\s\)\]\}、,]+|www\.[^\s\)\]\}、,]+", re.I)
# Short digit tokens (org contacts) vs the generic phone/ID markers.
_SHORT_DIGIT = re.compile(r"\b\d{3,4}\b")

# Sentinel using a control char that no digit/phone regex matches.
_SENTINEL_PREFIX = "\u0001"


def _normalize_contact(token: str) -> str:
    return re.sub(r"[\s\-]", "", token or "")


def _is_allowed_url(url: str) -> bool:
    """True when a URL's host is allowlisted (or a *.gov.ir host)."""
    if not url:
        return False
    m = re.match(r"(?:https?://)?(?:www\.)?([^/:\s]+)", url, re.I)
    if not m:
        return False
    host = m.group(1).lower()
    if any(host == d or host.endswith("." + d) for d in ALLOWED_URL_DOMAINS):
        return True
    return host.endswith(".gov.ir")


def _is_allowed_contact(token: str) -> bool:
    return _normalize_contact(token) in _ALLOWLIST_CONTACTS


_ALLOWLIST_CONTACTS = frozenset(_normalize_contact(c) for c in ORG_CONTACT_ALLOWLIST)


def redact_pii(text: Optional[str]) -> str:
    """Redact PII from ``text`` while preserving allowlisted org contacts/URLs.

    Protect allowlisted URLs and short org contacts with sentinels, run the
    standard :func:`hitl.strip_pii` redaction on the rest, then restore the
    sentinels.  Returns the input unchanged when None/empty.
    """
    if not text:
        return text or ""
    t = str(text)
    sentinels: dict[str, str] = {}

    def _protect(match: re.Match) -> str:
        token = match.group(0)
        if _is_allowed_url(token) or _is_allowed_contact(token):
            key = f"{_SENTINEL_PREFIX}{len(sentinels)}{_SENTINEL_PREFIX}"
            sentinels[key] = token
            return key
        return token

    # Protect allowlisted URLs and short org contacts in a single pass.
    # URLs first (they may contain digits/slashes), then short digit tokens.
    t = _URL_MARKER.sub(_protect, t)
    t = _SHORT_DIGIT.sub(_protect, t)

    # Standard redaction for everything else (phones, national IDs, emails,
    # long digit runs).  Allowlisted tokens are already sentineled and safe.
    t = hitl.strip_pii(t)

    # Restore allowlisted tokens verbatim.
    for key, val in sentinels.items():
        t = t.replace(key, val)
    return t


def strip_pii(text: Optional[str]) -> str:
    """Backwards-compatible alias: allowlist-aware redaction.

    Keeps existing call sites (scripts/hitl_approve.py) working while gaining
    the org-contact/URL allowlist behavior.  Prefer :func:`redact_pii`.
    """
    return redact_pii(text)