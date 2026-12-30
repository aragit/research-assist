# Dockerfile for the Medario QA bot (app image; LLM servers are separate profiles).
#
# Build:  docker build -t medario-qa-bot:local .
# Run:    docker compose --profile cpu_llamacpp up bot
# (or point RUNTIME_PROFILE/VLLM_BASE_URL at an external server)
#
# The image uses the system .venv-free pip install of requirements.txt.  The
# heavy embedding stack (sentence-transformers/torch) is optional; the bot falls
# back to a deterministic hash embedding when it is absent.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System libs for openpyxl/xlsx reading (minimal).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Application code + config + data (read-only mounts preferred at runtime).
COPY config ./config
COPY src ./src
COPY scripts ./scripts
# kb.sqlite is typically mounted/overwritten; include a placeholder if absent.
COPY data/processed/kb.sqlite ./data/processed/kb.sqlite

# Default: Gradio demo (override command for CLI/eval).
EXPOSE 7860
CMD ["python", "-m", "src.app_demo", "--gradio", "--db", "/app/data/processed/kb.sqlite"]