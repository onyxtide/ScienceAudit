#!/usr/bin/env bash
# Alternative to AI Jobs: Deploy a persistent Nebius Serverless vLLM Endpoint.
# Use this when you want to drive the GPU from Google Colab (ScienceAudit_Colab.ipynb)
# or from multiple lightweight CPU loops via an OpenAI-compatible HTTPS URL.
#
# IMPORTANT: Endpoints bill per-second while running. Stop or delete the endpoint when idle
# to preserve your $25 Nebius credits:
#   nebius ai endpoint stop --id <ENDPOINT_ID>
set -euo pipefail

PARENT_ID="${NEBIUS_PARENT_ID:-project-e00hsx7epr00yrcvz59wvn}"
SUBNET_ID="${NEBIUS_SUBNET_ID:-vpcsubnet-e00tpj7g635wvjs2yz}"
HF_SECRET="${NEBIUS_HF_SECRET:-mbsec-e00p6sd32jwxcq21gn@mbsecver-e00etyyyvdep7s1k18}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B}"
ENDPOINT_NAME="${ENDPOINT_NAME:-scienceaudit-vllm-h100}"

nebius ai endpoint create \
  --name "${ENDPOINT_NAME}" \
  --parent-id "${PARENT_ID}" \
  --image vllm/vllm-openai:latest \
  --port 8000 \
  --env-secret "HF_TOKEN=${HF_SECRET}" \
  --args "--model ${MODEL_ID} --max-model-len 32768 --enable-prefix-caching --gpu-memory-utilization 0.92" \
  --platform gpu-h100-sxm \
  --preset 1gpu-16vcpu-200gb \
  --disk-size 250Gi \
  --subnet-id "${SUBNET_ID}" \
  --public
