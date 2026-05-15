#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
VENV=/root/workspace/smart/Cricket/private-track/turbovision/.venv
export PATH="${VENV}/bin:${CUDA_HOME:-/usr/local/cuda}/bin:${PATH}"
exec "${VENV}/bin/vllm" serve qwen3-vl-4b-merged-vllm \
  --host 127.0.0.1 --port 8010 --dtype bfloat16 \
  --gpu-memory-utilization 0.55 --max-model-len 10000
