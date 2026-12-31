#!/usr/bin/env bash
# Runs inside the vllm/vllm-openai:latest container on Nebius H100 or H200 SXM.
# 1. Starts primary vLLM on 127.0.0.1:8000 (Qwen/Qwen3-32B)
# 2. If SECOND_MODEL is set (e.g. google/gemma-4-26B-A4B-it on H200 141GB), starts
#    second vLLM on 127.0.0.1:8001 as a live fallback / second reviewer
# 3. Runs scienceaudit-worker (5 parallel leases, Layer 1 + Layer 2) in a continuous loop,
#    flushing telemetry to HF_REPO_ID on SIGTERM before spot preemption.
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B}"
SECOND_MODEL="${SECOND_MODEL:-}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
CONCURRENCY="${CONCURRENCY:-5}"
BUDGET="${BUDGET:-5000}"
MAX_HOURS="${MAX_HOURS:-5.5}"
INCLUDE_REVIEWS="${INCLUDE_REVIEWS:-1}"
HF_REPO_ID="${HF_REPO_ID:-onyxtide/science-audit-hub}"
GIT_REPO="${GIT_REPO:-https://github.com/onyxtide/ScienceAudit.git}"

echo "[nebius-worker] Pre-flight check: verifying PUBLICPAPER_TOKEN before booting vLLM..."
PP_HTTP_CODE=$(curl -sS -o /tmp/pp_me.json -w "%{http_code}" \
  -H "Authorization: Bearer ${PUBLICPAPER_TOKEN:-}" \
  https://publicpaper.org/api/me/preferences || echo "000")
if [ "${PP_HTTP_CODE}" != "200" ]; then
  echo "[nebius-worker] FATAL: PUBLICPAPER_TOKEN rejected (HTTP ${PP_HTTP_CODE}): $(cat /tmp/pp_me.json 2>/dev/null || true)"
  echo "[nebius-worker] Exiting cleanly (code 0) so --restart-policy on-failure does not burn GPU credits in a loop."
  exit 0
fi
echo "[nebius-worker] PUBLICPAPER_TOKEN verified (HTTP 200)!"

echo "[nebius-worker] Installing scienceaudit from ${GIT_REPO}..."
python3 -m pip install -q --no-cache-dir "git+${GIT_REPO}" || {
  apt-get update -qq && apt-get install -y -qq git >/dev/null
  python3 -m pip install -q --no-cache-dir "git+${GIT_REPO}"
}

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do
    echo "[nebius-worker] Shutting down vLLM (PID ${pid})..."
    kill -TERM "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT

wait_for_vllm() {
  local port="$1"
  local pid="$2"
  local label="$3"
  echo "[nebius-worker] Waiting for ${label} vLLM /health on port ${port} (up to 20 min for first weight download)..."
  for i in $(seq 1 600); do
    if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[nebius-worker] ${label} vLLM is READY on port ${port} after $((i * 2))s!"
      return 0
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "[nebius-worker] ERROR: ${label} vLLM exited prematurely. Last 150 log lines:"
      tail -n 150 "/tmp/vllm_${port}.log"
      return 1
    fi
    if (( i % 15 == 0 )); then
      echo "[nebius-worker] ...still loading ${label} ($((i * 2))s): $(tail -n 1 "/tmp/vllm_${port}.log" 2>/dev/null || true)"
    fi
    sleep 2
  done
  echo "[nebius-worker] ERROR: ${label} vLLM timed out on port ${port}. Last 100 log lines:"
  tail -n 100 "/tmp/vllm_${port}.log" 2>/dev/null || true
  return 1
}

# Allocate VRAM cleanly:
# - Single model: 0.90 VRAM in BF16
# - Dual-model on H200 (141GB): primary uses pre-quantized Qwen/Qwen3-32B-FP8 (~33GB -> 0.44 util = ~62GB),
#   second model (Gemma-4-26B-A4B-it, ~52GB weights) uses 0.48 util = ~68GB.
PRIMARY_QUANT_ARGS=()
if [ -n "${SECOND_MODEL}" ]; then
  PRIMARY_GPU_UTIL="${PRIMARY_GPU_UTIL:-0.44}"
  SECOND_GPU_UTIL="${SECOND_GPU_UTIL:-0.48}"
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
  if [ "${PRIMARY_FP8:-1}" = "1" ] && ! echo "${MODEL_ID}" | grep -iq "fp8"; then
    PRIMARY_QUANT_ARGS=(--quantization fp8)
  fi
else
  PRIMARY_GPU_UTIL="${PRIMARY_GPU_UTIL:-0.90}"
fi

PRIMARY_ARGS=(
  --model "${MODEL_ID}"
  --host 127.0.0.1
  --port 8000
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${PRIMARY_GPU_UTIL}"
  --enable-prefix-caching
  "${PRIMARY_QUANT_ARGS[@]}"
)
if echo "${MODEL_ID}" | grep -iq "gemma-4"; then
  PRIMARY_ARGS+=(--limit-mm-per-prompt '{"image":0}')
fi

echo "[nebius-worker] Starting primary vLLM (${MODEL_ID}, gpu_util=${PRIMARY_GPU_UTIL}, quant=${PRIMARY_QUANT_ARGS[*]:-bf16})..."
python3 -m vllm.entrypoints.openai.api_server "${PRIMARY_ARGS[@]}" >/tmp/vllm_8000.log 2>&1 &
P1_PID=$!
PIDS+=("${P1_PID}")
wait_for_vllm 8000 "${P1_PID}" "primary (${MODEL_ID})"

FALLBACK_FLAGS=()
if [ -n "${SECOND_MODEL}" ]; then
  SECOND_ARGS=(
    --model "${SECOND_MODEL}"
    --host 127.0.0.1
    --port 8001
    --max-model-len "${MAX_MODEL_LEN}"
    --gpu-memory-utilization "${SECOND_GPU_UTIL}"
    --enable-prefix-caching
  )
  if echo "${SECOND_MODEL}" | grep -iq "gemma-4"; then
    SECOND_ARGS+=(--limit-mm-per-prompt '{"image":0}')
  fi
  echo "[nebius-worker] Starting second reviewer vLLM (${SECOND_MODEL}, gpu_util=${SECOND_GPU_UTIL})..."
  python3 -m vllm.entrypoints.openai.api_server "${SECOND_ARGS[@]}" >/tmp/vllm_8001.log 2>&1 &
  P2_PID=$!
  PIDS+=("${P2_PID}")
  wait_for_vllm 8001 "${P2_PID}" "second (${SECOND_MODEL})"
  FALLBACK_FLAGS=(
    --fallback-provider vllm
    --fallback-api-base http://127.0.0.1:8001/v1
    --fallback-model "${SECOND_MODEL}"
  )
fi

REVIEW_FLAG=()
if [ "${INCLUDE_REVIEWS}" = "1" ] || [ "${INCLUDE_REVIEWS}" = "true" ]; then
  REVIEW_FLAG=(--include-reviews)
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
  "${FALLBACK_FLAGS[@]}" \
  "${REVIEW_FLAG[@]}"
