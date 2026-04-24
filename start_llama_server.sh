#!/usr/bin/env bash
set -euo pipefail
cd /opt/nextcloud-rag
source /opt/nextcloud-rag/.env
exec /opt/llama.cpp/build/bin/llama-server   -m "$LLAMA_MODEL_PATH"   --host "$LLAMA_HOST"   --port "$LLAMA_PORT"   -c "$LLAMA_CTX_SIZE"   -t "$LLAMA_THREADS"   -ngl "$LLAMA_N_GPU_LAYERS"
