#!/usr/bin/env bash
# run_llm.sh — start a local OpenAI-compatible LLM server for the chosen profile.
#
# gpu_vllm    : vLLM serving an OpenAI-compatible /v1 endpoint (needs CUDA + model).
# cpu_llamacpp: llama.cpp `llama-server` (CPU, GGUF model).
#
# After starting, run the bot with the matching profile:
#   ./scripts/run_bot.sh --gpu     # or --cpu
#
# Env (see .env.example):
#   VLLM_MODEL / VLLM_BASE_URL        (gpu_vllm)
#   LLAMACPP_MODEL / LLAMACPP_BASE_URL (cpu_llamacpp)

set -euo pipefail
cd "$(dirname "$0")/.."

PROFILE="${1:-gpu_vllm}"

case "$PROFILE" in
  gpu_vllm)
    if ! command -v vllm >/dev/null 2>&1; then
      echo "ERROR: vLLM not installed. Install with: pip install vllm" >&2
      echo "  (or use --cpu for a CPU/llama.cpp setup)" >&2
      exit 1
    fi
    MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
    echo "[run_llm] starting vLLM with model=$MODEL on :8000"
    exec vllm serve "$MODEL" --port 8000 --served-model-name "${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
    ;;
  cpu_llamacpp)
    if ! command -v llama-server >/dev/null 2>&1; then
      echo "ERROR: llama-server not found in PATH." >&2
      echo "  Build/install llama.cpp and provide LLAMACPP_MODEL (GGUF path)." >&2
      exit 1
    fi
    MODEL="${LLAMACPP_MODEL:-./models/qwen2.5-7b-instruct-q4_k_m.gguf}"
    echo "[run_llm] starting llama-server with model=$MODEL on :8080"
    exec llama-server -m "$MODEL" --port 8080 --host 0.0.0.0
    ;;
  *)
    echo "Usage: $0 [gpu_vllm|cpu_llamacpp]" >&2
    exit 2
    ;;
esac