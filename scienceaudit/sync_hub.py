"""Mirror onyxtide/ScienceAudit (GitHub) <-> onyxtide/science-audit-hub (Hugging Face).

Prepends valid Hugging Face Dataset Card YAML frontmatter to README.md and mirrors
code, notebooks, deployment scripts, and triage reports to the HF Dataset repository
while preserving the large Parquet data files on Hugging Face.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import List, Optional

from huggingface_hub import HfApi

HF_DATASET_CARD_HEADER = """---
license: mit
task_categories:
  - text-classification
  - other
tags:
  - metascience
  - publicpaper
  - scientific-integrity
  - reproducibility
  - vllm
  - nebius
pretty_name: ScienceAudit Hub
---

"""


def build_hf_readme(github_readme_path: Path) -> str:
    content = github_readme_path.read_text(encoding="utf-8")
    if content.lstrip().startswith("---"):
        return content
    return HF_DATASET_CARD_HEADER + content


def sync_to_hf(repo_root: Path, hf_repo_id: str, dry_run: bool = False) -> None:
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token and not dry_run:
        raise RuntimeError("Missing HF_TOKEN environment variable for Hugging Face sync.")

    readme_path = repo_root / "README.md"
    hf_readme = build_hf_readme(readme_path)

    sync_folders = ["scienceaudit", "deploy", "notebooks", "reports"]
    if dry_run:
        print(f"[sync-hub] DRY-RUN target: {hf_repo_id}")
        print(f"[sync-hub] Would upload README.md ({len(hf_readme)} chars) with HF YAML card header")
        for folder in sync_folders:
            fpath = repo_root / folder
            if fpath.exists():
                files = [p for p in fpath.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
                print(f"[sync-hub] Would mirror {folder}/ ({len(files)} files)")
        return

    api = HfApi(token=hf_token)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_readme = Path(tmp) / "README.md"
        tmp_readme.write_text(hf_readme, encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(tmp_readme),
            path_in_repo="README.md",
            repo_id=hf_repo_id,
            repo_type="dataset",
            commit_message="Mirror README.md from onyxtide/ScienceAudit",
        )

    for folder in sync_folders:
        fpath = repo_root / folder
        if fpath.exists():
            api.upload_folder(
                folder_path=str(fpath),
                path_in_repo=folder,
                repo_id=hf_repo_id,
                repo_type="dataset",
                ignore_patterns=["__pycache__/*", "*.pyc", "*.pyo", ".DS_Store"],
                commit_message=f"Mirror {folder}/ from onyxtide/ScienceAudit",
            )
    print(f"[sync-hub] Mirrored README.md and {sync_folders} -> https://huggingface.co/datasets/{hf_repo_id}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Mirror GitHub ScienceAudit repo to Hugging Face Dataset Hub")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--hf-repo-id", default=os.environ.get("HF_REPO_ID", "onyxtide/science-audit-hub"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    sync_to_hf(Path(args.repo_root).resolve(), args.hf_repo_id, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
