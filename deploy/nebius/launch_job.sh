#!/usr/bin/env bash
# Launch a self-contained continuous PublicPaper H100 worker on Nebius Serverless AI Jobs.
# Auto-terminates after --timeout or when BUDGET is reached (zero idle GPU burn).
#
# Prerequisites:
#   1. Store PUBLICPAPER_TOKEN as a Nebius MysteryBox secret (or pass --env PUBLICPAPER_TOKEN=...)
#   2. Adjust PARENT_ID / SUBNET_ID / HF_SECRET if needed.
set -euo pipefail

PARENT_ID="${NEBIUS_PARENT_ID:-project-e00hsx7epr00yrcvz59wvn}"
SUBNET_ID="${NEBIUS_SUBNET_ID:-vpcsubnet-e00tpj7g635wvjs2yz}"
HF_SECRET="${NEBIUS_HF_SECRET:-mbsec-e00p6sd32jwxcq21gn@mbsecver-e00etyyyvdep7s1k18}"
PP_SECRET="${NEBIUS_PUBLICPAPER_SECRET:-}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B}"
JOB_NAME="${JOB_NAME:-publicpaper-h100-$(date +%Y%m%d-%H%M)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PP_ENV_ARGS=()
if [ -n "${PP_SECRET}" ]; then
  PP_ENV_ARGS=(--env-secret "PUBLICPAPER_TOKEN=${PP_SECRET}")
elif [ -n "${PUBLICPAPER_TOKEN:-}" ]; then
  PP_ENV_ARGS=(--env "PUBLICPAPER_TOKEN=${PUBLICPAPER_TOKEN}")
else
  echo "ERROR: Set NEBIUS_PUBLICPAPER_SECRET (recommended MysteryBox secret) or PUBLICPAPER_TOKEN." >&2
  exit 1
fi

nebius ai job create \
  --name "${JOB_NAME}" \
  --parent-id "${PARENT_ID}" \
  --image vllm/vllm-openai:latest \
  --env "MODEL_ID=${MODEL_ID}" \
  --env "MAX_MODEL_LEN=32768" \
  --env "CONCURRENCY=5" \
  --env "BUDGET=2000" \
  --env "MAX_HOURS=5.5" \
  --env "INCLUDE_REVIEWS=1" \
  --env "HF_REPO_ID=onyxtide/science-audit-hub" \
  --env-secret "HF_TOKEN=${HF_SECRET}" \
  "${PP_ENV_ARGS[@]}" \
  --container-command bash \
  --args "/mnt/files/start_vllm_and_worker.sh" \
  --platform gpu-h100-sxm \
  --preset 1gpu-16vcpu-200gb \
  --disk-size 250Gi \
  --subnet-id "${SUBNET_ID}" \
  --preemptible \
  --follows-spot-price \
  --inject-file "${SCRIPT_DIR}/start_vllm_and_worker.sh:/mnt/files/start_vllm_and_worker.sh" \
  --timeout 6h
