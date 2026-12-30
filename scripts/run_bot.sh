#!/usr/bin/env bash
# run_bot.sh — run the Medario QA bot (CLI or Gradio) with a chosen runtime.
#
# Usage:
#   ./scripts/run_bot.sh --gpu              # vLLM profile (default)
#   ./scripts/run_bot.sh --cpu              # llama.cpp profile
#   ./scripts/run_bot.sh --gpu --gradio     # launch Gradio UI (gpu profile)
#   ./scripts/run_bot.sh --cpu --gradio     # launch Gradio UI (cpu profile)
#   ./scripts/run_bot.sh --gpu --query "..." # single CLI query
#
# Env overrides (see .env.example): VLLM_BASE_URL, LLAMACPP_BASE_URL, etc.
set -euo pipefail

cd "$(dirname "$0")/.."

PROFILE="gpu_vllm"
MODE="cli"   # cli | gradio
QUERY=""
DB="${KB_PATH:-data/processed/kb.sqlite}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) PROFILE="gpu_vllm"; shift ;;
    --cpu) PROFILE="cpu_llamacpp"; shift ;;
    --gradio) MODE="gradio"; shift ;;
    --cli) MODE="cli"; shift ;;
    --query) QUERY="$2"; shift 2 ;;
    --db) DB="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

export RUNTIME_PROFILE="$PROFILE"
export KB_PATH="$DB"

PY=".venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "ERROR: .venv not found. Create it: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

echo "[run_bot] profile=$PROFILE mode=$MODE db=$DB"
if [[ "$MODE" == "gradio" ]]; then
  exec "$PY" -m src.app_demo --gradio --db "$DB"
else
  if [[ -n "$QUERY" ]]; then
    exec "$PY" -m src.rag.router --db "$DB" --query "$QUERY" --insurance-chip "${INSURANCE_CHIP:-همه}" --no-llm
  else
    echo "No --query provided. Example:"
    echo "  $0 --gpu --query \"Novorapid\" --insurance-chip \"تامین اجتماعی\""
    exit 2
  fi
fi