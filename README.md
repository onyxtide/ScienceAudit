# ScienceAudit

[![GitHub Repo](https://img.shields.io/badge/GitHub-onyxtide%2FScienceAudit-181717?logo=github)](https://github.com/onyxtide/ScienceAudit)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-onyxtide%2Fscience--audit--hub-FFD21E?logo=huggingface)](https://huggingface.co/datasets/onyxtide/science-audit-hub)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onyxtide/ScienceAudit/blob/main/notebooks/ScienceAudit_Colab.ipynb)

**ScienceAudit** is a mirrored GitHub + Hugging Face workbench for high-throughput scientific literature auditing:

1. **Native PublicPaper Parallel Worker (`scienceaudit-worker`)**: Runs up to **5 concurrent leases** (Layer 1 checks + Layer 2 full-paper reviews) against [PublicPaper](https://publicpaper.org/join.txt) using **Nebius H100 (vLLM)**, **Google Colab Ultra**, **Gemini**, or **OpenAI-compatible** models, with strict local quote/math verification and automatic Hugging Face telemetry checkpoints.
2. **PublicPaper `/api/intake` Feeder (`scienceaudit-intake`)**: Repurposes open-access DOIs from [`onyxtide/science-audit-hub`](https://huggingface.co/datasets/onyxtide/science-audit-hub) into PublicPaper's global pool (up to 180/min) so independent contributors can audit them under consensus.
3. **Forensic Triage & Metascience Observatory Bridge (`scienceaudit-triage`)**: Separates high-priority statistical mismatches from citation-graph noise and exports `reports/high_priority_dois.csv` formatted directly for [The Metascience Observatory's `fetchpdf` + `rngdetect`](https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector) GPU scanner.
4. **GitHub ↔ Hugging Face Mirror (`scienceaudit-sync`)**: Automatically reflects `README.md` (with HF Dataset Card YAML), `scienceaudit/`, `deploy/`, `notebooks/`, and `reports/` between [`onyxtide/ScienceAudit`](https://github.com/onyxtide/ScienceAudit) and [`onyxtide/science-audit-hub`](https://huggingface.co/datasets/onyxtide/science-audit-hub).

---

## Nebius GPU Deployment: Continuous Loop Job vs. Serverless Endpoint

Nebius Serverless gives you two clean ways to run continuous PublicPaper auditing on your H100 credits:

| Mode | Script | How It Works | Best For |
| --- | --- | --- | --- |
| **Serverless AI Job (Continuous Loop)** | `deploy/nebius/launch_job.sh` | Starts `vllm serve` locally inside the container + runs `scienceaudit-worker --concurrency 5 --include-reviews` in a loop until `--budget` or `--timeout 6h` ends, flushing telemetry to HF on `SIGTERM`. **Zero idle burn.** | Stretching \$25 spot H100 credits for maximum throughput (~5–15 hrs of continuous Layer 1 + Layer 2 checks). |
| **Serverless Endpoint (Persistent API)** | `deploy/nebius/launch_endpoint.sh` | Exposes `Qwen/Qwen3-32B` (or `google/gemma-4-26B-A4B-it`) as a persistent OpenAI-compatible HTTPS endpoint (`--port 8000`). Drive it from Colab (`notebooks/ScienceAudit_Colab.ipynb`) or local CPU. | Interactive Colab sessions or multi-tool use. **Remember to `nebius ai endpoint stop` when idle.** |

### Quick Start — Nebius H100 Continuous Loop Job
```bash
# Store your PublicPaper token in Nebius SecretStash (or export PUBLICPAPER_TOKEN)
export NEBIUS_PUBLICPAPER_SECRET="publicpaper-token"   # SecretStash secret name or ID
bash deploy/nebius/launch_job.sh
```

### Quick Start — Local / Colab CLI
```bash
pip install -e .

# 1. Run parallel PublicPaper worker (Layer 1 + Layer 2)
scienceaudit-worker --provider vllm --api-base http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-32B --concurrency 5 --include-reviews --budget 500

# 2. Feed top flagged OA DOIs from science-audit-hub into PublicPaper /api/intake
scienceaudit-intake --only-flagged --limit 200

# 3. Run forensic triage and generate reports/triage_summary.md + reports/high_priority_dois.csv
scienceaudit-triage --out-dir reports

# 4. Mirror GitHub <-> Hugging Face
scienceaudit-sync --repo-root . --hf-repo-id onyxtide/science-audit-hub
```

---

## Repository & Dataset Layout

```text
ScienceAudit / science-audit-hub
├── scienceaudit/
│   ├── client.py       # PublicPaper REST client (Layer 1, Layer 2, /api/intake, leases)
│   ├── verifiers.py    # Deterministic GRIM/p-value/Crossref prechecks & strict quote/schema gates
│   ├── llm.py          # Unified vLLM / OpenAI / Gemini JSON caller (fixes thinking-mode truncation)
│   ├── worker.py       # 5-parallel-lease continuous worker + HF telemetry sync
│   ├── intake.py       # Prioritized PublicPaper /api/intake feeder from HF parquet
│   ├── triage.py       # Forensic triage + Metascience Observatory fetchpdf/rngdetect CSV export
│   └── sync_hub.py     # GitHub <-> Hugging Face mirror utility
├── deploy/nebius/
│   ├── start_vllm_and_worker.sh
│   ├── launch_job.sh
│   └── launch_endpoint.sh
├── notebooks/
│   └── ScienceAudit_Colab.ipynb
├── reports/
│   ├── triage_summary.md
│   └── high_priority_dois.csv
└── .github/workflows/sync-hf.yml
```

*(Large Parquet datasets — `corpus_index.parquet`, `gpu_queue.parquet`, `nebius_results/`, and `telemetry/` — live on Hugging Face at [`onyxtide/science-audit-hub`](https://huggingface.co/datasets/onyxtide/science-audit-hub) while code, notebooks, and triage reports are mirrored across both.)*
