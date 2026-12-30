#!/usr/bin/env python3
"""OpenAI-compatible LLM client for the Medario QA bot.

Reads the profile from :mod:`config.runtime` (``gpu_vllm`` or
``cpu_llamacpp``) and exposes:

* ``health_check``  - clean connectivity/health probe against the endpoint.
* ``chat``          - minimal chat completion (OpenAI-compatible ``/chat/completions``).
* ``ask_json``      - strict JSON extraction with a deterministic fallback that
                      never invents codes/search strings when the endpoint is
                      offline or returns non-JSON.

The client degrades gracefully: if the endpoint is offline (connection error,
timeouts, non-200, or unparseable JSON/tool-call) it returns a structured
``LLMResult`` with ``ok=False`` and a ``degraded`` flag plus a reason, and
supplies a safe fallback response built only from already-known data (the
caller supplies that data via ``fallback``).  No code or search string is ever
synthesised by the model itself.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

from config.runtime import RuntimeConfig, load_runtime_config


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #

@dataclass
class LLMResult:
    """Outcome of a chat/JSON call.

    Attributes
    ----------
    ok:
        True when a real model response was obtained and parsed.
    content:
        The raw/parsed assistant text (or extracted JSON).
    data:
        Parsed JSON when ``expect_json`` was used and succeeded.
    degraded:
        True when we fell back because the endpoint was offline/unusable or
        the response could not be parsed.
    reason:
        Human-readable reason when ``degraded`` is True.
    model:
        The model that answered (or the configured model on fallback).
    latency_s:
        Wall-clock seconds for the attempt.
    """

    ok: bool
    content: str = ""
    data: Optional[Any] = None
    degraded: bool = False
    reason: str = ""
    model: str = ""
    latency_s: float = 0.0
    raw: str = ""

    def __bool__(self) -> bool:  # allow ``if result:``
        return self.ok


# --------------------------------------------------------------------------- #
# Health / connectivity
# --------------------------------------------------------------------------- #

def _resolve_base_url(config: RuntimeConfig) -> str:
    """Normalize the base URL to always include ``/v1`` and no trailing slash."""
    base = (config.base_url or "").strip().rstrip("/")
    if not base.endswith("/v1"):
        base = base + "/v1"
    return base


def health_check(config: Optional[RuntimeConfig] = None, timeout_s: Optional[float] = None) -> Dict[str, Any]:
    """Probe the configured endpoint for connectivity/health.

    Returns a dict with ``ok``, ``status_code``, ``latency_s``, ``model``
    (when discovered via ``/models``), and ``detail``.  Never raises.
    """
    cfg = config or load_runtime_config()
    timeout = timeout_s if timeout_s is not None else min(cfg.timeout_s, 5.0)
    base = _resolve_base_url(cfg)
    result: Dict[str, Any] = {
        "ok": False,
        "profile": cfg.profile,
        "base_url": base,
        "model": cfg.model,
        "status_code": None,
        "latency_s": None,
        "available_models": [],
        "detail": "",
    }
    started = time.perf_counter()
    try:
        # Try the /models endpoint first (cheap, reveals the served model).
        r = requests.get(f"{base}/models", timeout=timeout)
        result["latency_s"] = round(time.perf_counter() - started, 3)
        result["status_code"] = r.status_code
        if r.status_code == 200:
            try:
                payload = r.json()
            except Exception:
                payload = {}
            models = []
            if isinstance(payload, dict):
                models = [m.get("id") for m in payload.get("data", []) if isinstance(m, dict)]
            result["available_models"] = [m for m in models if m]
            # Accept the endpoint as healthy if /models responds 200.
            result["ok"] = True
            result["detail"] = "endpoint reachable"
            if cfg.model and cfg.model not in result["available_models"] and result["available_models"]:
                result["detail"] = (
                    f"endpoint reachable but configured model {cfg.model!r} not listed; "
                    f"available={result['available_models'][:3]}"
                )
        else:
            result["detail"] = f"HTTP {r.status_code} from /models"
    except requests.exceptions.ConnectTimeout:
        result["latency_s"] = round(time.perf_counter() - started, 3)
        result["detail"] = "connect timeout"
    except requests.exceptions.ReadTimeout:
        result["latency_s"] = round(time.perf_counter() - started, 3)
        result["detail"] = "read timeout"
    except requests.exceptions.ConnectionError as e:
        result["latency_s"] = round(time.perf_counter() - started, 3)
        result["detail"] = f"connection error: {type(e).__name__}"
    except Exception as e:  # pragma: no cover - defensive
        result["latency_s"] = round(time.perf_counter() - started, 3)
        result["detail"] = f"unexpected error: {e}"
    return result


# --------------------------------------------------------------------------- #
# Chat completion
# --------------------------------------------------------------------------- #

def _chat_request(
    config: RuntimeConfig,
    messages: List[Dict[str, str]],
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout_s: Optional[float] = None,
) -> requests.Response:
    """Issue a single chat completion request. Raises on transport errors."""
    base = _resolve_base_url(config)
    url = f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if getattr(config, "api_key", None) and config.api_key != "local":
        headers["Authorization"] = f"Bearer {config.api_key}"
    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature if temperature is None else temperature,
        "max_tokens": config.max_tokens if max_tokens is None else max_tokens,
    }
    timeout = timeout_s if timeout_s is not None else config.timeout_s
    return requests.post(url, headers=headers, json=payload, timeout=timeout)


def chat(
    messages: List[Dict[str, str]],
    config: Optional[RuntimeConfig] = None,
    *,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout_s: Optional[float] = None,
    expect_json: bool = False,
    fallback: Optional[str] = None,
) -> LLMResult:
    """Call the configured endpoint and return an :class:`LLMResult`.

    If ``expect_json`` is True the assistant content is parsed as JSON and
    placed in ``result.data``.  Any transport/parse failure yields a degraded
    result.  When ``fallback`` is provided it is used as ``content`` on
    degradation (callers pass already-known, non-invented text).
    """
    cfg = config or load_runtime_config()
    started = time.perf_counter()
    try:
        resp = _chat_request(
            cfg,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
    except requests.exceptions.ConnectTimeout:
        return LLMResult(
            ok=False,
            degraded=True,
            reason="connect timeout",
            model=cfg.model,
            latency_s=time.perf_counter() - started,
            content=fallback or "",
        )
    except requests.exceptions.ReadTimeout:
        return LLMResult(
            ok=False,
            degraded=True,
            reason="read timeout",
            model=cfg.model,
            latency_s=time.perf_counter() - started,
            content=fallback or "",
        )
    except requests.exceptions.ConnectionError as e:
        return LLMResult(
            ok=False,
            degraded=True,
            reason=f"connection error: {type(e).__name__}",
            model=cfg.model,
            latency_s=time.perf_counter() - started,
            content=fallback or "",
        )
    except Exception as e:  # pragma: no cover - defensive
        return LLMResult(
            ok=False,
            degraded=True,
            reason=f"unexpected error: {e}",
            model=cfg.model,
            latency_s=time.perf_counter() - started,
            content=fallback or "",
        )

    latency = time.perf_counter() - started
    if resp.status_code != 200:
        return LLMResult(
            ok=False,
            degraded=True,
            reason=f"HTTP {resp.status_code}",
            model=cfg.model,
            latency_s=latency,
            content=fallback or "",
        )

    try:
        payload = resp.json()
    except Exception:
        return LLMResult(
            ok=False,
            degraded=True,
            reason="invalid JSON from endpoint",
            model=cfg.model,
            latency_s=latency,
            content=fallback or "",
        )

    # Extract assistant content from OpenAI-compatible response
    try:
        choice = payload["choices"][0]
        message = choice.get("message", {})
        content = message.get("content") or ""
        # Tool-call fallback: if there is a tool call, use its arguments text.
        if not content and message.get("tool_calls"):
            tcs = message["tool_calls"]
            parts = []
            for tc in tcs:
                fn = tc.get("function", {})
                args = fn.get("arguments")
                if args:
                    parts.append(args)
            content = "\n".join(parts)
    except Exception:
        return LLMResult(
            ok=False,
            degraded=True,
            reason="malformed response shape",
            model=cfg.model,
            latency_s=latency,
            content=fallback or "",
        )

    if expect_json:
        try:
            data = json.loads(content)
        except Exception:
            # Strict JSON: do NOT silently accept non-JSON; degrade.
            return LLMResult(
                ok=False,
                degraded=True,
                reason="expected JSON but got non-JSON content",
                model=cfg.model,
                latency_s=latency,
                content=content,
                raw=content,
            )
        return LLMResult(
            ok=True,
            content=content,
            data=data,
            model=cfg.model,
            latency_s=latency,
            raw=content,
        )

    return LLMResult(
        ok=True,
        content=content,
        model=cfg.model,
        latency_s=latency,
        raw=content,
    )


def ask_json(
    prompt: str,
    config: Optional[RuntimeConfig] = None,
    *,
    system: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout_s: Optional[float] = None,
    fallback: Optional[Any] = None,
) -> LLMResult:
    """Ask the model for a strict JSON object.

    The prompt is wrapped in a JSON-instruction.  If the endpoint is offline or
    returns non-JSON, the result is degraded and ``fallback`` (default ``{}``)
    is returned in ``data`` so callers never see invented content.
    """
    cfg = config or load_runtime_config()
    sys_msg = system or (
        "You are a precise assistant. Always reply with a single valid JSON "
        "object and nothing else. Do not invent codes, IDs, or search strings."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": prompt},
    ]
    result = chat(
        messages,
        cfg,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
        expect_json=True,
        fallback=json.dumps(fallback) if fallback is not None else "",
    )
    if not result.ok:
        # Ensure data holds the safe fallback (never invented by the model).
        result.data = fallback if fallback is not None else {}
        result.content = fallback if fallback is not None else ""
    return result


def run_health_check() -> int:
    """CLI: print health status and exit 0 if reachable, else 1."""
    res = health_check()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    import sys

    if "--health" in sys.argv:
        sys.exit(run_health_check())
    print("Usage: python -m src.llm.client --health")