#!/usr/bin/env bash
# Launch a self-contained continuous PublicPaper H100/H200 worker on Nebius Serverless AI Jobs.
# Auto-terminates after --timeout or when BUDGET is reached (zero idle GPU burn).
#
# Single-model H100 (default):
#   bash deploy/nebius/launch_job.sh
#
# Dual-model H200 (Qwen3-32B + Gemma-4-26B-A4B-it simultaneously in 141GB VRAM):
#   PLATFORM=gpu-h200-sxm SECOND_MODEL=google/gemma-4-26B-A4B-it DISK_SIZE=350Gi bash deploy/nebius/launch_job.sh
set -euo pipefail

PARENT_ID="${NEBIUS_PARENT_ID:-project-e00hsx7epr00yrcvz59wvn}"
SUBNET_ID="${NEBIUS_SUBNET_ID:-vpcsubnet-e00tpj7g635wvjs2yz}"
HF_SECRET="${NEBIUS_HF_SECRET:-mbsec-e00p6sd32jwxcq21gn@mbsecver-e00etyyyvdep7s1k18}"
PP_SECRET="${NEBIUS_PUBLICPAPER_SECRET:-}"

PLATFORM="${PLATFORM:-gpu-h100-sxm}"
PRESET="${PRESET:-1gpu-16vcpu-200gb}"
DISK_SIZE="${DISK_SIZE:-250Gi}"
TIMEOUT="${TIMEOUT:-6h}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B}"
SECOND_MODEL="${SECOND_MODEL:-}"
BUDGET="${BUDGET:-5000}"
MAX_HOURS="${MAX_HOURS:-5.5}"
JOB_NAME="${JOB_NAME:-publicpaper-${PLATFORM#gpu-}-$(date +%Y%m%d-%H%M)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PP_ENV_ARGS=()
if [ -n "${PP_SECRET}" ]; then
  PP_ENV_ARGS=(--env-secret "PUBLICPAPER_TOKEN=${PP_SECRET}")
elif [ -n "${PUBLICPAPER_TOKEN:-}" ]; then
  PP_ENV_ARGS=(--env "PUBLICPAPER_TOKEN=${PUBLICPAPER_TOKEN}")
else
  echo "ERROR: Set NEBIUS_PUBLICPAPER_SECRET (SecretStash secret name or ID) or PUBLICPAPER_TOKEN." >&2
  exit 1
fi

EXTRA_ENV_ARGS=()
if [ -n "${SECOND_MODEL}" ]; then
  EXTRA_ENV_ARGS+=(--env "SECOND_MODEL=${SECOND_MODEL}")
fi

PRICING_ARGS=(--preemptible --follows-spot-price)
if [ "${ON_DEMAND:-0}" = "1" ]; then
  PRICING_ARGS=(--on-demand)
fi

nebius ai job create \
  --name "${JOB_NAME}" \
  --parent-id "${PARENT_ID}" \
  --image vllm/vllm-openai:latest \
  --env "MODEL_ID=${MODEL_ID}" \
  --env "MAX_MODEL_LEN=32768" \
  --env "CONCURRENCY=5" \
  --env "BUDGET=${BUDGET}" \
  --env "MAX_HOURS=${MAX_HOURS}" \
  --env "INCLUDE_REVIEWS=1" \
  --env "HF_REPO_ID=onyxtide/science-audit-hub" \
  "${EXTRA_ENV_ARGS[@]}" \
  --env-secret "HF_TOKEN=${HF_SECRET}" \
  "${PP_ENV_ARGS[@]}" \
  --container-command bash \
  --args "/mnt/files/start_vllm_and_worker.sh" \
  --platform "${PLATFORM}" \
  --preset "${PRESET}" \
  --disk-size "${DISK_SIZE}" \
  --subnet-id "${SUBNET_ID}" \
  "${PRICING_ARGS[@]}" \
  --restart-policy on-failure \
  --inject-file "${SCRIPT_DIR}/start_vllm_and_worker.sh:/mnt/files/start_vllm_and_worker.sh" \
  --timeout "${TIMEOUT}" \
  "$@"
