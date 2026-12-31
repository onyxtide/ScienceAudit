"""Repurpose onyxtide/science-audit-hub DOIs into PublicPaper's global pool via POST /api/intake.

PublicPaper intentionally prevents self-assigning specific DOIs, but POST /api/intake lets
you add open-access papers to the shared verification pool (rate limit: 180/min) so
independent accounts can audit them.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import polars as pl
from huggingface_hub import hf_hub_download

import urllib.error
import urllib.parse
import urllib.request

from scienceaudit.client import PublicPaperClient

EPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EPMC_HEALTH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6199253/fullTextXML"


def check_epmc_health() -> tuple[bool, int]:
    """Verify Europe PMC fullTextXML is healthy before running an intake batch."""
    req = urllib.request.Request(EPMC_HEALTH_URL, headers={"User-Agent": "ScienceAudit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return 200 <= resp.status < 300, resp.status
    except urllib.error.HTTPError as exc:
        return False, exc.code
    except Exception:
        return False, 0


def resolve_pmcid_for_doi(doi: str) -> Optional[str]:
    """Resolve an open-access PMCID for a DOI via Europe PMC search."""
    try:
        qs = urllib.parse.urlencode({"query": f'DOI:"{doi}"', "format": "json", "resultType": "lite"})
        req = urllib.request.Request(f"{EPMC_SEARCH_URL}?{qs}", headers={"User-Agent": "ScienceAudit/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            hits = json.loads(resp.read().decode("utf-8")).get("resultList", {}).get("result", [])
        if hits and hits[0].get("isOpenAccess") == "Y" and hits[0].get("pmcid"):
            return str(hits[0]["pmcid"])
    except Exception:
        pass
    return None


def clean_doi(raw: Optional[str]) -> str:
    if not raw:
        return ""
    s = raw.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:", "DOI:"):
        if s.lower().startswith(prefix.lower()):
            s = s[len(prefix):]
    return s.strip().rstrip(".")


def prioritize_candidates(corpus_df: pl.DataFrame, queue_df: pl.DataFrame) -> pl.DataFrame:
    """Rank DOIs for PublicPaper /api/intake: stat flags & full-text XML first, then citation count."""
    priority_expr = (
        pl.when(pl.col("flag_factor").str.contains("Factor A"))
        .then(100)
        .when(pl.col("flag_factor").str.contains("Factor C"))
        .then(60)
        .when(pl.col("flag_factor").str.contains("Factor B"))
        .then(20)
        .otherwise(0)
    )

    q_agg = (
        queue_df.with_columns(
            pl.col("doi").map_elements(clean_doi, return_dtype=pl.String).alias("norm_doi"),
            priority_expr.alias("flag_priority"),
        )
        .filter(pl.col("norm_doi") != "")
        .group_by("norm_doi")
        .agg(
            pl.col("flag_priority").max().alias("max_flag_priority"),
            pl.col("flag_factor").unique().str.join("; ").alias("flag_factors"),
            pl.len().alias("flag_count"),
        )
    )

    c_norm = (
        corpus_df.with_columns(
            pl.col("doi").map_elements(clean_doi, return_dtype=pl.String).alias("norm_doi")
        )
        .filter((pl.col("norm_doi") != "") & (~pl.col("is_retracted_ground_truth")))
        .unique(subset=["norm_doi"])
    )

    merged = (
        c_norm.join(q_agg, on="norm_doi", how="left")
        .with_columns(
            pl.col("max_flag_priority").fill_null(0),
            pl.col("flag_count").fill_null(0),
            pl.col("flag_factors").fill_null(""),
        )
        .sort(
            by=["max_flag_priority", "has_fulltext_xml", "cited_by_count"],
            descending=[True, True, True],
        )
    )
    return merged


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Submit prioritized OA DOIs from HF dataset to PublicPaper /api/intake")
    ap.add_argument("--hf-repo-id", default=os.environ.get("HF_REPO_ID", "onyxtide/science-audit-hub"))
    ap.add_argument("--local-dir", default="", help="Optional local folder containing corpus_index.parquet & gpu_queue.parquet")
    ap.add_argument("--limit", type=int, default=100, help="Max DOIs to submit in this run")
    ap.add_argument("--only-flagged", action="store_true", help="Only submit DOIs that triggered a local flag")
    ap.add_argument("--sleep", type=float, default=0.5, help="Seconds between /api/intake calls (cap is 180/min)")
    ap.add_argument("--checkpoint", default="loop_state/intake_checkpoint.json")
    ap.add_argument("--skip-health-check", action="store_true", help="Skip Europe PMC fullTextXML pre-flight check")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    if args.local_dir:
        corpus_path = Path(args.local_dir) / "corpus_index.parquet"
        queue_path = Path(args.local_dir) / "gpu_queue.parquet"
    else:
        corpus_path = Path(hf_hub_download(repo_id=args.hf_repo_id, filename="corpus_index.parquet", repo_type="dataset", token=hf_token))
        queue_path = Path(hf_hub_download(repo_id=args.hf_repo_id, filename="gpu_queue.parquet", repo_type="dataset", token=hf_token))

    corpus_df = pl.read_parquet(corpus_path)
    queue_df = pl.read_parquet(queue_path)
    ranked = prioritize_candidates(corpus_df, queue_df)
    if args.only_flagged:
        ranked = ranked.filter(pl.col("flag_count") > 0)

    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    seen: Dict[str, Any] = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}

    pending = [r for r in ranked.to_dicts() if r["norm_doi"] not in seen][: args.limit]
    print(f"[intake] Total ranked candidates: {ranked.height} | Already processed: {len(seen)} | This batch: {len(pending)}")

    if args.dry_run:
        for row in pending[:15]:
            print(
                f"  DRY-RUN doi={row['norm_doi']} | xml={row['has_fulltext_xml']} | "
                f"cites={row['cited_by_count']} | flags={row['flag_factors'] or 'none'}"
            )
        return 0

    if not args.skip_health_check:
        ok, code = check_epmc_health()
        if not ok:
            print(
                f"[intake] Aborting: Europe PMC fullTextXML returned HTTP {code}. "
                "PublicPaper /api/intake relies on Europe PMC for OA JATS XML; retry once EPMC recovers "
                "(or pass --skip-health-check)."
            )
            return 2

    client = PublicPaperClient()
    stats = {"accepted": 0, "already_or_closed": 0, "errors": 0}
    for idx, row in enumerate(pending, 1):
        doi = row["norm_doi"]
        pmcid = resolve_pmcid_for_doi(doi)
        status, body = client.intake(pmcid=pmcid) if pmcid else client.intake(doi=doi)
        seen[doi] = {"pmcid": pmcid, "http_status": status, "error": body.get("error") if status >= 400 else None}
        if 200 <= status < 300:
            stats["accepted"] += 1
        elif status in (400, 404, 409, 422):
            stats["already_or_closed"] += 1
        else:
            stats["errors"] += 1

        if idx % 10 == 0 or idx == len(pending):
            ckpt_path.write_text(json.dumps(seen, indent=2), encoding="utf-8")
            print(f"[intake] {idx}/{len(pending)} -> {stats} (last: {pmcid or doi} HTTP {status})", flush=True)
        time.sleep(max(args.sleep, 0.35))

    print(f"[intake] Complete: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
