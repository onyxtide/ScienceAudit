"""Unit tests for ScienceAudit verifiers, LLM parser, and intake ranking."""

import pytest

from scienceaudit.llm import parse_json_lenient
from scienceaudit.verifiers import (
    compute_stat_prechecks,
    grim_check,
    normalize_and_sanitize_submission,
    normalize_and_verify_review,
    verify_submission_locally,
)


def test_grim_check():
    # 4.31 with n=12: 52/12 = 4.333, 51/12 = 4.25 -> impossible!
    assert grim_check("4.31", 12)["consistent"] is False
    # 4.25 with n=12: 51/12 = 4.25 -> possible!
    assert grim_check("4.25", 12)["consistent"] is True


def test_pvalue_precheck():
    res = compute_stat_prechecks("We observed t(18) = 2.10, p = .050 in the primary outcome.")
    assert len(res["pvalue_candidates"]) == 1
    assert abs(res["pvalue_candidates"][0]["recomputed_two_tailed_p"] - 0.05008) < 0.001


def test_layer1_normalization_and_verification():
    lease = {
        "lease_id": "lease_123",
        "item": {
            "id": "item_1",
            "kind": "statistic",
            "text": "Table 1. Mean score was 4.25 (N = 12) after Bonferroni adjustment.",
        },
    }
    raw = {
        "skip": False,
        "submission": {
            "quote": "Mean score was 4.25 (N = 12)",
            "extraction": {"check": "grim", "mean": "4.25", "n": 12, "doi": "10.9999/hallucinated"},
            "label": "consistent",
            "benign_explanations_checked": ["multiplicity_or_sphericity_correction", "invalid_key"],
        },
    }
    sub = normalize_and_sanitize_submission(raw, lease_id="lease_123", kind="statistic", model_name="Qwen/Qwen3-32B")
    assert "doi" not in sub["extraction"]  # Unprinted DOI stripped!
    assert sub["benign_explanations_checked"] == ["multiplicity_or_sphericity_correction"]
    ok, reason = verify_submission_locally(lease, sub)
    assert ok, reason


def test_layer2_review_quote_folding():
    assignment = {
        "kind": "paper_review",
        "paper_id": "paper_abc",
        "title": "Randomized trial of intervention X",
        "abstract": "We enrolled N = 120 adults across two arms.",
        "full_text": "Participants\u2019 outcomes improved signi\ufb01cantly (p < 0.01) over 12 weeks.\nData are publicly archived on Zenodo.",
    }
    raw = {
        "study_design": "rct",
        "claims_match_results": "supported",
        "evidence_strength": "moderate",
        "data_available": True,
        "code_available": False,
        "preregistered": False,
        "conflicts_disclosed": True,
        "sample_size_summary": "N = 120 adults across two arms",
        "core_claims": [
            {
                "claim": "The intervention significantly improved participant outcomes over 12 weeks.",
                "quote": "Participants' outcomes improved significantly (p < 0.01) over 12 weeks.",
            }
        ],
        "key_limitations": [
            {
                "category": "sample_size",
                "note": "Modest sample size of 120 adults limits subgroup power.",
                "quote": "We enrolled N = 120 adults across two arms.",
            }
        ],
        "open_questions": [
            {
                "question": "Does the effect persist beyond 12 weeks?",
                "quote": "Participants' outcomes improved significantly (p < 0.01) over 12 weeks.",
            }
        ],
        "key_concepts": ["randomized trial", "intervention", "12-week outcomes"],
    }
    ok, reason, clean = normalize_and_verify_review(raw, assignment, "Qwen/Qwen3-32B")
    assert ok, reason
    assert clean["paper_id"] == "paper_abc"
    assert clean["model"] == "Qwen/Qwen3-32B"


def test_parse_json_lenient_strips_thinking():
    qwen_out = "<think>Let me verify 51/12 = 4.25.</think>\n```json\n{\"verdict\": \"consistent\"}\n```"
    assert parse_json_lenient(qwen_out) == {"verdict": "consistent"}

    gemma_out = "<|channel>thought\nchecking...\n<channel|>{\"verdict\": \"ok\"}"
    assert parse_json_lenient(gemma_out) == {"verdict": "ok"}

    with pytest.raises(ValueError, match="truncated inside thinking block"):
        parse_json_lenient("<|channel>thought\nrunning out of tokens...")
