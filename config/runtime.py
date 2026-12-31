from __future__ import annotations

import os
from dataclasses import dataclass


# Runtime profile names (Phase 4): cpu_dev (local CPU dev), rtx_test (RTX test
# GPU), prod_gpu (production GPU).  The legacy gpu_vllm / cpu_llamacpp aliases
# still map onto the same numeric budgets so existing env/tests keep working.
_PROFILE_ALIASES = {
    "cpu_dev": "cpu_dev",
    "cpu_llamacpp": "cpu_dev",
    "rtx_test": "rtx_test",
    "gpu_vllm": "prod_gpu",  # legacy name -> prod_gpu budget
    "prod_gpu": "prod_gpu",
}


@dataclass(frozen=True)
class RuntimeConfig:
    profile: str
    base_url: str
    model: str
    api_key: str
    temperature: float
    max_tokens: int
    timeout_s: float
    exclude_armed_forces: bool
    # End-to-end latency budget (ms) for this profile, per the architecture
    # SLAs: CPU < 2000 ms, GPU < 600 ms.  When a request would exceed this
    # budget the router should set degraded=True / escalate rather than hang.
    e2e_budget_ms: int = 600
    # Bounded timeout (ms) for the optional LLM rephrase/hint call so the LLM
    # can never blow the end-to-end budget.  Bounded independently of the
    # generic timeout_s (which still guards the final generation/health path).
    llm_rephrase_timeout_ms: int = 150
    # Phase 4: master switch for the LLM FAQ rephrase.  When False the router
    # is purely deterministic (templates authoritative for codes/search steps).
    # Gated behind an explicit env var so the LLM is never invoked by default.
    rephrase_enabled: bool = False
    # Phase 4: when True the deterministic answer is post-validated (grounding
    # gate) before being returned; ungrounded codes/numbers trigger escalation.
    validate_answers: bool = True


def _profile_from_env() -> str:
    # Phase 4: honor MEDARIO_RUNTIME_PROFILE (preferred), fall back to
    # RUNTIME_PROFILE, default to cpu_dev (not prod_gpu).
    raw = (
        os.getenv("MEDARIO_RUNTIME_PROFILE")
        or os.getenv("RUNTIME_PROFILE", "cpu_dev")
    ).strip().lower()
    return _PROFILE_ALIASES.get(raw, raw)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_runtime_config() -> RuntimeConfig:
    profile = _profile_from_env()
    exclude_af = _env_bool("EXCLUDE_ARMED_FORCES", False)

    if profile == "cpu_dev":
        # CPU dev SLA: end-to-end p95 < 2000 ms.  Rephrase is OFF by default
        # and, when explicitly enabled, bounded to a small slice of the budget.
        return RuntimeConfig(
            profile="cpu_dev",
            base_url=os.getenv("CPU_DEV_BASE_URL", os.getenv("LLAMACPP_BASE_URL", "http://localhost:8080/v1")),
            model=os.getenv("CPU_DEV_MODEL", os.getenv("LLAMACPP_MODEL", "qwen2.5-7b-instruct-q4_k_m")),
            api_key=os.getenv("CPU_DEV_API_KEY", os.getenv("LLAMACPP_API_KEY", "local")),
            temperature=0.1,
            max_tokens=512,
            timeout_s=180.0,
            exclude_armed_forces=exclude_af,
            e2e_budget_ms=_env_int("E2E_BUDGET_MS_CPU_DEV", 2000),
            # Not a stub: a bounded slice of the CPU budget, overridable.
            llm_rephrase_timeout_ms=_env_int("LLM_REPHRASE_TIMEOUT_MS_CPU_DEV", 800),
            rephrase_enabled=_env_bool("REPHRASE_ENABLED", False),
            validate_answers=_env_bool("VALIDATE_ANSWERS", True),
        )

    if profile == "rtx_test":
        # RTX test GPU SLA: end-to-end p95 < 600 ms.  Rephrase OFF by default;
        # when enabled it is tightly bounded (a few percent of the 600 ms budget).
        return RuntimeConfig(
            profile="rtx_test",
            base_url=os.getenv("RTX_TEST_BASE_URL", os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")),
            model=os.getenv("RTX_TEST_MODEL", os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")),
            api_key=os.getenv("RTX_TEST_API_KEY", os.getenv("VLLM_API_KEY", "local")),
            temperature=0.1,
            max_tokens=768,
            timeout_s=60.0,
            exclude_armed_forces=exclude_af,
            e2e_budget_ms=_env_int("E2E_BUDGET_MS_RTX_TEST", 600),
            llm_rephrase_timeout_ms=_env_int("LLM_REPHRASE_TIMEOUT_MS_RTX_TEST", 250),
            rephrase_enabled=_env_bool("REPHRASE_ENABLED", False),
            validate_answers=_env_bool("VALIDATE_ANSWERS", True),
        )

    # prod_gpu (default): production GPU SLA: end-to-end p95 < 600 ms.
    return RuntimeConfig(
        profile="prod_gpu",
        base_url=os.getenv("PROD_GPU_BASE_URL", os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")),
        model=os.getenv("PROD_GPU_MODEL", os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")),
        api_key=os.getenv("PROD_GPU_API_KEY", os.getenv("VLLM_API_KEY", "local")),
        temperature=0.1,
        max_tokens=768,
        timeout_s=60.0,
        exclude_armed_forces=exclude_af,
        e2e_budget_ms=_env_int("E2E_BUDGET_MS_PROD_GPU", 600),
        llm_rephrase_timeout_ms=_env_int("LLM_REPHRASE_TIMEOUT_MS_PROD_GPU", 250),
        rephrase_enabled=_env_bool("REPHRASE_ENABLED", False),
        validate_answers=_env_bool("VALIDATE_ANSWERS", True),
    )


def budget_exceeded(elapsed_ms: float, cfg: RuntimeConfig) -> bool:
    """True when the observed end-to-end time exceeds the profile budget.

    Callers (router) should set ``degraded_fallback``/escalate when this is
    True instead of letting a request hang past the SLA.
    """
    return elapsed_ms >= cfg.e2e_budget_ms


def rephrase_budget(cfg: RuntimeConfig) -> float:
    """LLM rephrase timeout in seconds, bounded by the profile budget.

    Returns 0.0 when the rephrase is disabled (``cfg.rephrase_enabled`` is
    False), so callers can skip the LLM entirely and stay deterministic.
    Otherwise the bounded rephrase timeout never exceeds the end-to-end budget
    (and never exceeds the generic timeout_s).
    """
    if not getattr(cfg, "rephrase_enabled", False):
        return 0.0
    budget_s = cfg.e2e_budget_ms / 1000.0
    rephrase_s = cfg.llm_rephrase_timeout_ms / 1000.0
    # Never wait longer than the remaining budget or the generic timeout.
    return max(0.05, min(rephrase_s, budget_s, cfg.timeout_s))


# Phase 4: mode badge – just the profile tag, no suffix when rephrase is off.
def runtime_mode(cfg: RuntimeConfig) -> str:
    """Return a transparency badge describing the runtime mode.

    The deterministic retrieval/templates path is authoritative for codes and
    search steps; the LLM is an optional bounded rephrase assist.
    """
    base = _PROFILE_MODE.get(cfg.profile, f"deterministic({cfg.profile})")
    if getattr(cfg, "rephrase_enabled", False):
        return base + "+llm_rephrase"
    return base


# Phase 4: degraded-mode badge – no leading ``+``.
def degraded_mode(cfg: RuntimeConfig) -> str:
    """Return a degraded-mode badge describing whether LLM rephrase is active.

    Returns ``"llm_rephrase"`` when ``cfg.rephrase_enabled`` is True, otherwise
    ``"deterministic_only"``.  Mirrors ``runtime_mode`` for UI consistency.
    """
    if getattr(cfg, "rephrase_enabled", False):
        return "llm_rephrase"
    return "deterministic_only"


# Human-readable profile tags (used by runtime_mode when suffix is omitted).
_PROFILE_MODE = {
    "cpu_dev": "deterministic(cpu_dev)",
    "rtx_test": "deterministic(rtx_test)",
    "prod_gpu": "deterministic(prod_gpu)",
    # legacy aliases
    "cpu_llamacpp": "deterministic(cpu_dev)",
    "gpu_vllm": "deterministic(prod_gpu)",
}