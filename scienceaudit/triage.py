"""Forensic triage of onyxtide/science-audit-hub + Metascience Observatory (fetchpdf/rngdetect) export."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

import polars as pl
from huggingface_hub import HfApi, hf_hub_download

from scienceaudit.intake import clean_doi


def run_triage(
    corpus_path: Path,
    queue_path: Path,
    second_opinion_path: Optional[Path],
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_df = pl.read_parquet(corpus_path)
    queue_df = pl.read_parquet(queue_path)
    p2_df = pl.read_parquet(second_opinion_path) if second_opinion_path and second_opinion_path.exists() else None

    queue_norm = queue_df.with_columns(
        pl.col("doi").map_elements(clean_doi, return_dtype=pl.String).alias("norm_doi"),
        pl.when(pl.col("flag_factor").str.contains("Factor A"))
        .then(pl.lit("tier1_stat_mismatch"))
        .when(pl.col("flag_factor").str.contains("Factor C"))
        .then(pl.lit("tier2_tortured_phrase"))
        .when(pl.col("flag_factor").str.contains("Calibration"))
        .then(pl.lit("calibration_control"))
        .otherwise(pl.lit("tier3_retracted_citation"))
        .alias("triage_tier"),
    )

    corpus_meta = corpus_df.select(["work_id", "title", "cited_by_count", "is_retracted_ground_truth"])
    enriched = queue_norm.join(corpus_meta, on="work_id", how="left")

    if p2_df is not None:
        p2_slim = p2_df.select(["queue_row_id", "verdict", "benign_key", "confidence", "reasoning"]).rename({
            "verdict": "p2_verdict",
            "benign_key": "p2_benign_key",
            "confidence": "p2_confidence",
            "reasoning": "p2_reasoning",
        })
        enriched = enriched.join(p2_slim, on="queue_row_id", how="left")

    # Save enriched triage parquet
    triage_parquet = out_dir / "repurposed_triage.parquet"
    enriched.write_parquet(triage_parquet)

    # Export high-priority DOIs (all Tier 1 stat mismatches + Tier 2 tortured phrases + full-text XML flagged papers)
    # Formatted with a `DOI` column so Metascience Observatory's `fetchpdf` & `rngdetect` can consume it directly!
    high_prio = (
        enriched.filter(
            (pl.col("norm_doi") != "")
            & (pl.col("triage_tier").is_in(["tier1_stat_mismatch", "tier2_tortured_phrase"]) | pl.col("has_fulltext_xml"))
            & (pl.col("triage_tier") != "calibration_control")
        )
        .unique(subset=["norm_doi"])
        .sort(by=["triage_tier", "cited_by_count"], descending=[False, True])
        .select([
            pl.col("norm_doi").alias("DOI"),
            "work_id",
            "title",
            "cited_by_count",
            "triage_tier",
            "flag_factor",
            "exact_quote",
            "deterministic_payload",
            "has_fulltext_xml",
        ])
    )
    csv_path = out_dir / "high_priority_dois.csv"
    high_prio.write_csv(csv_path)

    # Build Markdown triage report
    tier_counts = enriched.group_by("triage_tier").len().sort("len", descending=True).to_dicts()
    factor_counts = enriched.group_by("flag_factor").len().sort("len", descending=True).to_dicts()
    p2_counts = p2_df.group_by("verdict").len().sort("len", descending=True).to_dicts() if p2_df is not None else []

    stat_rows = enriched.filter(pl.col("triage_tier") == "tier1_stat_mismatch").select(
        ["norm_doi", "cited_by_count", "flag_factor", "exact_quote", "deterministic_payload"]
    ).to_dicts()

    lines = [
        "# ScienceAudit Forensic Triage Report",
        "",
        "Automated triage of [`onyxtide/science-audit-hub`](https://huggingface.co/datasets/onyxtide/science-audit-hub) "
        "to separate verifiable statistical leads from citation-graph noise and prepare high-priority DOIs for "
        "[PublicPaper `/api/intake`](https://publicpaper.org/join.txt) and "
        "[The Metascience Observatory (`fetchpdf` + `rngdetect`)](https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector).",
        "",
        "## Corpus & Queue Overview",
        f"- **Corpus indexed**: {corpus_df.height:,} OpenAlex works ({corpus_df.filter(pl.col('has_fulltext_xml')).height:,} with full-text XML, {corpus_df.filter(pl.col('is_retracted_ground_truth')).height:,} known retracted)",
        f"- **Queued candidate flags**: {queue_df.height:,} rows",
        f"- **Exported high-priority DOIs (`high_priority_dois.csv`)**: {high_prio.height:,} unique DOIs (ready for `fetchpdf` + `rngdetect`)",
        "",
        "## Queue Breakdown by Triage Tier",
        "| Triage Tier | Rows | Notes |",
        "| --- | ---: | --- |",
    ]
    tier_notes = {
        "tier1_stat_mismatch": "Highest priority — reproducible mathematical/statistical discrepancies",
        "tier2_tortured_phrase": "Medium priority — verify context manually (e.g., 'human services' is often legitimate)",
        "tier3_retracted_citation": "Low priority — citing a retracted work is not itself misconduct; check citation context",
        "calibration_control": "Internal positive controls (known retracted papers)",
    }
    for row in tier_counts:
        t = row["triage_tier"]
        lines.append(f"| `{t}` | {row['len']:,} | {tier_notes.get(t, '')} |")

    lines += ["", "## Breakdown by Flag Factor", "| Flag Factor | Rows |", "| --- | ---: |"]
    for row in factor_counts:
        lines.append(f"| {row['flag_factor']} | {row['len']:,} |")

    if p2_counts:
        lines += [
            "",
            "## Prior Nebius Pass-2 (`second_opinion_chunk_0000.parquet`) Audit",
            "| Verdict | Rows |",
            "| --- | ---: |",
        ]
        for row in p2_counts:
            lines.append(f"| `{row['verdict']}` | {row['len']:,} |")
        lines.append("")
        lines.append(
            "> **Root cause fixed in v1.0**: Most prior Pass-2 rows hit `TRUNCATED_THOUGHT` because Gemma 4's thinking "
            "block exhausted `max_tokens=1792` before emitting JSON. The rebuilt worker sets `enable_thinking=False` "
            "(or `max_tokens=4096`) and enforces JSON mode."
        )

    lines += ["", "## Tier 1 Statistical Mismatch Candidates (Manual / PublicPaper Verification Required)"]
    if stat_rows:
        lines += ["| DOI | Citations | Factor | Quote | Payload |", "| --- | ---: | --- | --- | --- |"]
        for r in stat_rows:
            q_clean = str(r["exact_quote"] or "").replace("|", "\\|").replace("\n", " ")[:120]
            p_clean = str(r["deterministic_payload"] or "").replace("|", "\\|").replace("\n", " ")[:140]
            lines.append(f"| `{r['norm_doi']}` | {r['cited_by_count']} | {r['flag_factor']} | {q_clean} | {p_clean} |")
    else:
        lines.append("_No Tier 1 statistical mismatches found._")

    lines += [
        "",
        "## Next Steps (Responsible Disclosure & Verification)",
        "1. **PublicPaper Pool**: Run `scienceaudit-intake --only-flagged --limit 200` to submit these open-access DOIs to `POST /api/intake` so independent agents verify them under PublicPaper consensus.",
        "2. **Metascience Observatory `rngdetect` GPU Scan**:",
        "   ```bash",
        "   fetchpdf reports/high_priority_dois.csv -o papers/triage --make-subfolder --get-xml-or-html-and-pdf --download-data-artifacts",
        "   rngdetect screen papers/triage --out runs/triage --margin-bits auto",
        "   rngdetect summary runs/triage",
        "   ```",
        "3. **Human Review First**: Never publish raw automated flags as accusations of misconduct. Manually verify every candidate (or confirm via independent multi-model consensus) before sharing with PubPeer, Blacklight (`hello@blacklight.science`), or The Metascience Observatory (`info@metascienceobservatory.org`).",
    ]

    report_path = out_dir / "triage_summary.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[triage] Wrote {report_path}, {csv_path} ({high_prio.height} DOIs), and {triage_parquet}")
    return report_path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Forensic triage of science-audit-hub dataset")
    ap.add_argument("--hf-repo-id", default=os.environ.get("HF_REPO_ID", "onyxtide/science-audit-hub"))
    ap.add_argument("--local-dir", default="", help="Optional local folder with downloaded parquet files")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--upload-hf", action="store_true", help="Upload triage outputs back to Hugging Face")
    args = ap.parse_args(argv)

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    if args.local_dir:
        base = Path(args.local_dir)
        corpus_path = base / "corpus_index.parquet"
        queue_path = base / "gpu_queue.parquet"
        p2_path = base / "second_opinion_chunk_0000.parquet"
    else:
        corpus_path = Path(hf_hub_download(repo_id=args.hf_repo_id, filename="corpus_index.parquet", repo_type="dataset", token=hf_token))
        queue_path = Path(hf_hub_download(repo_id=args.hf_repo_id, filename="gpu_queue.parquet", repo_type="dataset", token=hf_token))
        try:
            p2_path = Path(
                hf_hub_download(
                    repo_id=args.hf_repo_id,
                    filename="nebius_results/second_opinion_chunk_0000.parquet",
                    repo_type="dataset",
                    token=hf_token,
                )
            )
        except Exception:
            p2_path = None

    out_dir = Path(args.out_dir)
    run_triage(corpus_path, queue_path, p2_path, out_dir)

    if args.upload_hf and hf_token:
        api = HfApi(token=hf_token)
        for fname in ("triage_summary.md", "high_priority_dois.csv", "repurposed_triage.parquet"):
            fpath = out_dir / fname
            if fpath.exists():
                api.upload_file(
                    path_or_fileobj=str(fpath),
                    path_in_repo=f"reports/{fname}",
                    repo_id=args.hf_repo_id,
                    repo_type="dataset",
                )
        print(f"[triage] Uploaded reports/ to {args.hf_repo_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
