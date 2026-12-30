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
    )
