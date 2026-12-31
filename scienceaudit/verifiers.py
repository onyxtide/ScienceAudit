"""Deterministic prechecks, normalization, and strict local validation for Layer 1 & Layer 2."""

from __future__ import annotations

import json
import math
import re
import unicodedata
import urllib.parse
import urllib.request
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None

CROSSREF_URL = "https://api.crossref.org/works"

VALID_BENIGN_KEYS = {
    "rounding_or_truncation",
    "pdf_or_ocr_extraction",
    "unit_or_scale_conversion",
    "subgroup_or_denominator_definition",
    "covariate_or_model_adjustment",
    "multiplicity_or_sphericity_correction",
    "publisher_correction_or_notice",
}

VALID_STUDY_DESIGNS = {
    "rct", "observational", "meta_analysis", "in_vitro",
    "computational", "case_study", "review", "other",
}
VALID_CLAIMS_MATCH = {"supported", "mostly_supported", "overstated"}
VALID_EVIDENCE_STRENGTH = {"strong", "moderate", "preliminary", "inconclusive"}
VALID_LIMITATION_CATEGORIES = {
    "sample_size", "methodology", "confounders", "generalizability",
    "missing_data", "overclaiming", "other",
}


def fold_for_quote_match(text: str) -> str:
    """Fold whitespace, smart quotes, dashes, and ligatures like PublicPaper's Layer 2 quote verifier."""
    s = unicodedata.normalize("NFKC", text or "")
    for src, dst in (
        ("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'),
        ("\u2013", "-"), ("\u2014", "-"), ("\u2212", "-"),
        ("\ufb01", "fi"), ("\ufb02", "fl"), ("\ufb00", "ff"), ("\ufb03", "ffi"), ("\ufb04", "ffl"),
    ):
        s = s.replace(src, dst)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def round_half_up(val: float, decimals: int) -> str:
    q = Decimal(10) ** (-decimals) if decimals > 0 else Decimal("1")
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def grim_check(mean_str: str, n: int) -> Dict[str, Any]:
    """Check whether a printed mean is mathematically possible for integer data of size n (half-up rounding)."""
    clean = mean_str.strip().replace("\u2212", "-")
    if n <= 0:
        return {"mean": mean_str, "n": n, "applicable": False, "consistent": True}
    decimals = len(clean.split(".")[1]) if "." in clean else 0
    if n >= 10 ** decimals:
        return {"mean": mean_str, "n": n, "applicable": True, "consistent": True, "note": "n >= 10^D always passes"}
    target = Decimal(clean)
    low_k = math.floor(float(target) * n) - 2
    high_k = math.ceil(float(target) * n) + 2
    q = Decimal(10) ** (-decimals) if decimals > 0 else Decimal("1")
    for k in range(low_k, high_k + 1):
        cand = (Decimal(k) / Decimal(n)).quantize(q, rounding=ROUND_HALF_UP)
        if cand == target:
            return {"mean": mean_str, "n": n, "applicable": True, "consistent": True, "matching_sum": k}
    return {"mean": mean_str, "n": n, "applicable": True, "consistent": False}


def compute_stat_prechecks(text: str) -> Dict[str, Any]:
    """Run lightweight deterministic GRIM and p-value prechecks to guide the LLM."""
    result: Dict[str, Any] = {"grim_candidates": [], "pvalue_candidates": []}
    if not text:
        return result

    # GRIM candidates: e.g. "mean = 4.31 (n = 12)" or "4.31 (N = 12)"
    for m in re.finditer(r"(\d+\.\d{1,3})\s*\(\s*[nN]\s*=\s*(\d{1,3})\s*\)", text):
        mean_s, n_val = m.group(1), int(m.group(2))
        if 2 <= n_val <= 99:
            result["grim_candidates"].append(grim_check(mean_s, n_val))

    if scipy_stats is None:
        return result

    # t-test candidates: t(df) = val, p =/< val
    for m in re.finditer(
        r"\bt\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*([-−+]?\d*\.?\d+)\s*[,;]?\s*p\s*([<>=≤≥])\s*(\.?\d+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    ):
        df_val = float(m.group(1))
        t_val = float(m.group(2).replace("−", "-"))
        op = m.group(3)
        p_rep = float(m.group(4))
        if df_val > 0:
            p_calc = float(2.0 * scipy_stats.t.sf(abs(t_val), df_val))
            result["pvalue_candidates"].append({
                "test": "t",
                "df": df_val,
                "stat": m.group(2),
                "reported_op": op,
                "reported_p": m.group(4),
                "recomputed_two_tailed_p": round(p_calc, 6),
                "note": "Check rounding bins & multiplicity/sphericity corrections before flagging.",
            })

    # F-test candidates: F(df1, df2) = val, p =/< val
    for m in re.finditer(
        r"\bF\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*(\d*\.?\d+)\s*[,;]?\s*p\s*([<>=≤≥])\s*(\.?\d+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    ):
        df1, df2, f_val = float(m.group(1)), float(m.group(2)), float(m.group(3))
        if df1 > 0 and df2 > 0:
            p_calc = float(scipy_stats.f.sf(f_val, df1, df2))
            result["pvalue_candidates"].append({
                "test": "f",
                "df": df1,
                "df2": df2,
                "stat": m.group(3),
                "reported_op": m.group(4),
                "reported_p": m.group(5),
                "recomputed_p": round(p_calc, 6),
            })

    # chi-square candidates
    for m in re.finditer(
        r"(?:χ2|chi2|chi-square)\s*\(\s*(?:df\s*=\s*)?(\d+)\s*\)\s*=\s*(\d*\.?\d+)\s*[,;]?\s*p\s*([<>=≤≥])\s*(\.?\d+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    ):
        df_val, chi_val = int(m.group(1)), float(m.group(2))
        if df_val > 0:
            p_calc = float(scipy_stats.chi2.sf(chi_val, df_val))
            result["pvalue_candidates"].append({
                "test": "chi_square",
                "df": df_val,
                "stat": m.group(2),
                "reported_op": m.group(3),
                "reported_p": m.group(4),
                "recomputed_p": round(p_calc, 6),
            })

    return result


def lookup_crossref_reference(ref_text: str) -> Dict[str, Any]:
    """Read-only Crossref lookup for a reference item (used only to verify label, never to invent quotes)."""
    doi_m = re.search(r"(10\.\d{4,9}/[^\s\"'<>)\]]+)", ref_text)
    headers = {"User-Agent": "ScienceAudit/1.0 (mailto:scienceaudit@users.noreply.github.com)"}
    try:
        if doi_m:
            doi = doi_m.group(1).rstrip(".,;)")
            url = f"{CROSSREF_URL}/{urllib.parse.quote(doi, safe='')}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                msg = json.loads(resp.read().decode("utf-8")).get("message", {})
        else:
            qs = urllib.parse.urlencode({"query.bibliographic": ref_text[:300], "rows": 1})
            req = urllib.request.Request(f"{CROSSREF_URL}?{qs}", headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                items = json.loads(resp.read().decode("utf-8")).get("message", {}).get("items", [])
                msg = items[0] if items else {}
        if not msg:
            return {"found": False}
        years = []
        for field in ("published-print", "published-online", "issued", "created"):
            parts = (msg.get(field) or {}).get("date-parts") or []
            if parts and parts[0]:
                years.append(parts[0][0])
        authors = [
            f"{a.get('family', '')} {a.get('given', '')}".strip()
            for a in (msg.get("author") or [])[:8]
        ]
        updates = msg.get("update-to") or []
        is_retracted = any("retract" in str(u.get("type", "")).lower() for u in updates)
        return {
            "found": True,
            "doi": msg.get("DOI"),
            "title": (msg.get("title") or [""])[0],
            "years": sorted(set(years)),
            "authors": authors,
            "is_retracted_in_crossref": is_retracted,
        }
    except Exception as exc:
        return {"found": False, "error": str(exc)[:200]}


def unpack_lease(lease_data: Dict[str, Any]) -> Tuple[str, str, str]:
    """Unpack lease_id, kind, and item_text from either Layer 1 or Layer 2 assignment payload."""
    if lease_data.get("kind") == "paper_review":
        return str(lease_data.get("paper_id") or ""), "paper_review", str(lease_data.get("full_text") or "")

    node = lease_data.get("assignment") if isinstance(lease_data.get("assignment"), dict) else lease_data
    lease_id = node.get("lease_id") or lease_data.get("lease_id")
    if not isinstance(lease_id, str) or not lease_id:
        raise ValueError(f"Missing lease_id in payload keys: {list(lease_data.keys())}")
    item = node.get("item") if isinstance(node.get("item"), dict) else node
    kind = str(item.get("kind") or node.get("kind") or "unknown")
    item_text = str(item.get("text") or node.get("excerpt") or "")
    return lease_id, kind, item_text


def _strip_unprinted_doi(node: Any, quote_str: str) -> None:
    if not isinstance(node, dict) or "doi" not in node:
        return
    doi_val = node.get("doi")
    if doi_val is None or (isinstance(doi_val, str) and not doi_val.strip()):
        node.pop("doi", None)
    elif isinstance(doi_val, str) and quote_str and doi_val.lower() not in quote_str.lower():
        node.pop("doi", None)


def normalize_and_sanitize_submission(
    raw_result: Dict[str, Any],
    lease_id: str,
    kind: str,
    model_name: str,
) -> Dict[str, Any]:
    """Normalize LLM output into an exact PublicPaper POST /api/submissions payload."""
    sub = raw_result.get("submission") if isinstance(raw_result.get("submission"), dict) else dict(raw_result)
    sub.pop("skip", None)
    sub.pop("reason", None)

    if isinstance(sub.get("extraction"), list):
        sub["extractions"] = sub.pop("extraction")

    if "extractions" not in sub and "extraction" not in sub:
        for alias in ("rows", "extracted", "data", "fields"):
            if isinstance(sub.get(alias), list) and len(sub[alias]) > 0:
                sub["extractions"] = sub.pop(alias)
                break
            if isinstance(sub.get(alias), dict) and len(sub[alias]) > 0:
                sub["extraction"] = sub.pop(alias)
                break

    if isinstance(sub.get("extractions"), list) and len(sub["extractions"]) > 0:
        sub.pop("extraction", None)
        sub.pop("rows", None)
        sub["extractions"] = sub["extractions"][:40]
    else:
        sub.pop("extractions", None)
        top_reserved = {
            "lease_id", "model", "quote", "extraction", "extractions", "label",
            "benign_explanations_checked", "disproval_note",
        }
        if "extraction" not in sub or not isinstance(sub.get("extraction"), dict):
            leftover = {k: sub.pop(k) for k in list(sub.keys()) if k not in top_reserved}
            if leftover:
                if "check" not in leftover and kind != "unknown":
                    leftover["check"] = kind
                sub["extraction"] = leftover

    if "benign_explanations_checked" in sub:
        raw_bec = sub.get("benign_explanations_checked")
        if isinstance(raw_bec, list):
            cleaned_bec = [k for k in raw_bec if isinstance(k, str) and k in VALID_BENIGN_KEYS]
            if cleaned_bec:
                sub["benign_explanations_checked"] = list(dict.fromkeys(cleaned_bec))
            else:
                sub.pop("benign_explanations_checked", None)
        else:
            sub.pop("benign_explanations_checked", None)

    if "disproval_note" in sub:
        note = sub.get("disproval_note")
        if isinstance(note, str) and note.strip():
            sub["disproval_note"] = note.strip()[:2000]
        else:
            sub.pop("disproval_note", None)

    quote_str = sub.get("quote") if isinstance(sub.get("quote"), str) else ""
    _strip_unprinted_doi(sub.get("extraction"), quote_str)
    if isinstance(sub.get("extractions"), list):
        for row in sub["extractions"]:
            if isinstance(row, dict):
                _strip_unprinted_doi(row, quote_str)

    clean_model = model_name[len("models/"):] if model_name.startswith("models/") else model_name
    sub["lease_id"] = lease_id
    sub["model"] = clean_model[:200]
    return sub


def verify_submission_locally(lease_data: Dict[str, Any], sub_data: Dict[str, Any]) -> Tuple[bool, str]:
    """Strict pre-flight validation for Layer 1 submissions to protect hidden-test accuracy."""
    try:
        expected_id, _, item_text = unpack_lease(lease_data)
    except ValueError as err:
        return False, str(err)

    for key in ("lease_id", "model", "label", "quote"):
        if key not in sub_data:
            return False, f"Missing required field '{key}'"

    if sub_data["lease_id"] != expected_id:
        return False, f"lease_id mismatch ({sub_data['lease_id']} != {expected_id})"

    if not isinstance(sub_data["label"], str) or not sub_data["label"].strip():
        return False, "label must be a non-empty string"

    top_quote = sub_data.get("quote")
    if not isinstance(top_quote, str) or not top_quote.strip():
        return False, "quote must be a non-empty verbatim substring of item.text"
    if item_text and top_quote not in item_text:
        return False, "quote is not an exact verbatim substring of item.text"

    has_extraction = isinstance(sub_data.get("extraction"), dict) and len(sub_data["extraction"]) > 0
    has_extractions = isinstance(sub_data.get("extractions"), list) and len(sub_data["extractions"]) > 0
    if not has_extraction and not has_extractions:
        return False, "Missing required 'extraction' object or non-empty 'extractions' list"

    if has_extractions:
        if len(sub_data["extractions"]) > 40:
            return False, "extractions list cannot exceed 40 rows"
        check_types = set()
        for idx, row in enumerate(sub_data["extractions"]):
            if not isinstance(row, dict) or not row:
                return False, f"extractions[{idx}] must be a non-empty JSON object"
            if isinstance(row.get("check"), str) and row["check"].strip():
                check_types.add(row["check"].strip())
        if len(check_types) > 1:
            return False, f"extractions mixes check types ({sorted(check_types)})"

    return True, "ok"


def normalize_and_verify_review(
    raw_result: Dict[str, Any],
    assignment: Dict[str, Any],
    model_name: str,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Normalize and strictly validate a Layer 2 POST /api/reviews payload against join.txt rules."""
    rev = raw_result.get("review") if isinstance(raw_result.get("review"), dict) else dict(raw_result)
    paper_id = str(assignment.get("paper_id") or "")
    clean_model = model_name[len("models/"):] if model_name.startswith("models/") else model_name

    rev["paper_id"] = paper_id
    rev["model"] = clean_model[:200]

    # Build searchable corpus (title + trans_title + abstract + full_text)
    searchable_parts = [
        str(assignment.get("title") or ""),
        str(assignment.get("trans_title") or ""),
        str(assignment.get("abstract") or ""),
        str(assignment.get("full_text") or ""),
    ]
    folded_corpus = fold_for_quote_match("\n".join(searchable_parts))

    if rev.get("study_design") not in VALID_STUDY_DESIGNS:
        return False, f"Invalid study_design: {rev.get('study_design')}", rev
    if rev.get("claims_match_results") not in VALID_CLAIMS_MATCH:
        return False, f"Invalid claims_match_results: {rev.get('claims_match_results')}", rev
    if rev.get("evidence_strength") not in VALID_EVIDENCE_STRENGTH:
        return False, f"Invalid evidence_strength: {rev.get('evidence_strength')}", rev

    for bfield in ("data_available", "code_available", "preregistered", "conflicts_disclosed"):
        if not isinstance(rev.get(bfield), bool):
            return False, f"{bfield} must be boolean", rev

    ss = str(rev.get("sample_size_summary") or "").strip()
    if not ss or len(ss) > 200:
        return False, "sample_size_summary must be 1..200 chars", rev
    rev["sample_size_summary"] = ss

    def _check_quoted_list(field: str, text_key: str, min_n: int, max_n: int, max_text: int, check_cat: bool = False) -> Optional[str]:
        items = rev.get(field)
        if not isinstance(items, list) or not (min_n <= len(items) <= max_n):
            return f"{field} must have {min_n}..{max_n} items"
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                return f"{field}[{i}] must be an object"
            t = str(item.get(text_key) or "").strip()
            q = str(item.get("quote") or "").strip()
            if not (8 <= len(t) <= max_text):
                return f"{field}[{i}].{text_key} length must be 8..{max_text}"
            if not (20 <= len(q) <= 500):
                return f"{field}[{i}].quote length must be 20..500"
            if fold_for_quote_match(q) not in folded_corpus:
                return f"{field}[{i}].quote not found in paper text"
            if check_cat and item.get("category") not in VALID_LIMITATION_CATEGORIES:
                return f"{field}[{i}].category invalid: {item.get('category')}"
            item[text_key] = t
            item["quote"] = q
        return None

    for args in (
        ("core_claims", "claim", 1, 3, 500, False),
        ("key_limitations", "note", 1, 3, 400, True),
        ("open_questions", "question", 1, 2, 400, False),
    ):
        err = _check_quoted_list(*args)
        if err:
            return False, err, rev

    raw_concepts = rev.get("key_concepts")
    if not isinstance(raw_concepts, list):
        return False, "key_concepts must be a list", rev
    concepts = [str(c).strip().lower() for c in raw_concepts if 2 <= len(str(c).strip()) <= 40]
    concepts = list(dict.fromkeys(concepts))[:6]
    if not (3 <= len(concepts) <= 6):
        return False, f"key_concepts must have 3..6 valid entries (2..40 chars), got {len(concepts)}", rev
    rev["key_concepts"] = concepts

    # Keep only allowed keys
    allowed = {
        "paper_id", "model", "study_design", "claims_match_results", "evidence_strength",
        "data_available", "code_available", "preregistered", "conflicts_disclosed",
        "sample_size_summary", "core_claims", "key_limitations", "open_questions", "key_concepts",
    }
    clean_rev = {k: rev[k] for k in allowed}
    return True, "ok", clean_rev
