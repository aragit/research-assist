from dataclasses import dataclass
import os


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
    # Defaults mirror the GPU budget so direct construction (e.g. unit tests)
    # stays valid; load_runtime_config() always sets the per-profile value.
    e2e_budget_ms: int = 600
    # Bounded timeout (ms) for the optional LLM rephrase/hint call so the LLM
    # can never blow the end-to-end budget.  Bounded independently of the
    # generic timeout_s (which still guards the final generation/health path).
    llm_rephrase_timeout_ms: int = 150


def budget_exceeded(elapsed_ms: float, cfg: RuntimeConfig) -> bool:
    """True when the observed end-to-end time exceeds the profile budget.

    Callers (router) should set ``degraded_fallback``/escalate when this is
    True instead of letting a request hang past the SLA.
    """
    return elapsed_ms >= cfg.e2e_budget_ms


def rephrase_budget(cfg: RuntimeConfig) -> float:
    """LLM rephrase timeout in seconds, bounded by the profile budget.

    Ensures the bounded rephrase timeout never exceeds the end-to-end budget
    (and never exceeds the generic timeout_s).
    """
    budget_s = cfg.e2e_budget_ms / 1000.0
    rephrase_s = cfg.llm_rephrase_timeout_ms / 1000.0
    # Never wait longer than the remaining budget or the generic timeout.
    return max(0.05, min(rephrase_s, budget_s, cfg.timeout_s))


def load_runtime_config() -> RuntimeConfig:
    profile = os.getenv("RUNTIME_PROFILE", "gpu_vllm").strip().lower()
    exclude_af = os.getenv("EXCLUDE_ARMED_FORCES", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }

    if profile == "cpu_llamacpp":
        return RuntimeConfig(
            profile="cpu_llamacpp",
            base_url=os.getenv("LLAMACPP_BASE_URL", "http://localhost:8080/v1"),
            model=os.getenv("LLAMACPP_MODEL", "qwen2.5-7b-instruct-q4_k_m"),
            api_key=os.getenv("LLAMACPP_API_KEY", "local"),
            temperature=0.1,
            max_tokens=512,
            timeout_s=180.0,
            exclude_armed_forces=exclude_af,
            # CPU SLA: end-to-end p95 < 2000 ms.  LLM rephrase is bounded to a
            # small slice so the deterministic path can still meet budget.
            e2e_budget_ms=int(os.getenv("E2E_BUDGET_MS_CPU", "2000")),
            llm_rephrase_timeout_ms=int(os.getenv("LLM_REPHRASE_TIMEOUT_MS_CPU", "400")),
        )

    return RuntimeConfig(
        profile="gpu_vllm",
        base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
        model=os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        api_key=os.getenv("VLLM_API_KEY", "local"),
        temperature=0.1,
        max_tokens=768,
        timeout_s=60.0,
        exclude_armed_forces=exclude_af,
        # GPU SLA: end-to-end p95 < 600 ms.  Rephrase is tightly bounded.
        e2e_budget_ms=int(os.getenv("E2E_BUDGET_MS_GPU", "600")),
        llm_rephrase_timeout_ms=int(os.getenv("LLM_REPHRASE_TIMEOUT_MS_GPU", "150")),
    )
