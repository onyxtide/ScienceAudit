#!/usr/bin/env bash
# Runs inside the vllm/vllm-openai:latest container on Nebius H100 SXM.
# 1. Starts vLLM locally on 127.0.0.1:8000 (continuous batching for 5 parallel leases)
# 2. Clones/installs onyxtide/ScienceAudit
# 3. Runs scienceaudit-worker in a continuous loop until BUDGET or MAX_HOURS is reached,
#    flushing telemetry to HF_REPO_ID on SIGTERM before spot preemption.
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
CONCURRENCY="${CONCURRENCY:-5}"
BUDGET="${BUDGET:-2000}"
MAX_HOURS="${MAX_HOURS:-5.5}"
INCLUDE_REVIEWS="${INCLUDE_REVIEWS:-1}"
HF_REPO_ID="${HF_REPO_ID:-onyxtide/science-audit-hub}"
GIT_REPO="${GIT_REPO:-https://github.com/onyxtide/ScienceAudit.git}"

echo "[nebius-worker] Installing scienceaudit from ${GIT_REPO}..."
python3 -m pip install -q --no-cache-dir "git+${GIT_REPO}" || {
  apt-get update -qq && apt-get install -y -qq git >/dev/null
  python3 -m pip install -q --no-cache-dir "git+${GIT_REPO}"
}

VLLM_EXTRA_ARGS=""
if echo "${MODEL_ID}" | grep -iq "gemma-4"; then
  VLLM_EXTRA_ARGS="--limit-mm-per-prompt {\"image\":0}"
fi

echo "[nebius-worker] Starting vLLM server for ${MODEL_ID} (max_model_len=${MAX_MODEL_LEN})..."
python3 -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_ID}" \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  ${VLLM_EXTRA_ARGS} \
  >/tmp/vllm.log 2>&1 &
VLLM_PID=$!

cleanup() {
  echo "[nebius-worker] Shutting down vLLM (PID ${VLLM_PID})..."
  kill -TERM "${VLLM_PID}" 2>/dev/null || true
  wait "${VLLM_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "[nebius-worker] Waiting for vLLM /health on port 8000..."
for i in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[nebius-worker] vLLM is READY after ${i}s!"
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[nebius-worker] ERROR: vLLM exited prematurely. Last 50 log lines:"
    tail -n 50 /tmp/vllm.log
    exit 1
  fi
  sleep 2
done

REVIEW_FLAG=""
if [ "${INCLUDE_REVIEWS}" = "1" ] || [ "${INCLUDE_REVIEWS}" = "true" ]; then
  REVIEW_FLAG="--include-reviews"
fi

echo "[nebius-worker] Launching parallel PublicPaper worker (concurrency=${CONCURRENCY}, budget=${BUDGET})..."
python3 -m scienceaudit.worker \
  --provider vllm \
  --api-base http://127.0.0.1:8000/v1 \
  --model "${MODEL_ID}" \
  --concurrency "${CONCURRENCY}" \
  --budget "${BUDGET}" \
  --hours "${MAX_HOURS}" \
  --sleep 0.2 \
  --hf-repo-id "${HF_REPO_ID}" \
  ${REVIEW_FLAG}
