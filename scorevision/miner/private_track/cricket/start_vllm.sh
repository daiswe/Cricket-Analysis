#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${VLLM_MODEL_PATH:-scorevision/miner/private_track/cricket/qwen3-vl-4b-merged-vllm}"
HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8010}"

if [[ "${SKIP_VLLM:-}" == "1" ]]; then
  echo "SKIP_VLLM=1: vLLM server disabled" >&2
  exit 0
fi

if ! python3 -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "ERROR: CUDA unavailable — vLLM cannot start (cricket miner needs a GPU)." >&2
  echo "  Start the container with GPU access, e.g. docker run --gpus all ..." >&2
  echo "  For API-only smoke tests without inference, set SKIP_VLLM=1." >&2
  exit 0
fi

exec vllm serve "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype bfloat16 \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.55}" \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-10000}"
