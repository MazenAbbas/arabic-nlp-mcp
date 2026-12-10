import json
import subprocess
import sys

import pytest

from arabic_nlp_mcp.arabizi import prepare_arabizi_query, validate_query_rewrite
from arabic_nlp_mcp.models import ArabiziPreparationResult, RewriteValidationResult


def test_mixed_query_preserves_clinical_terms_and_builds_auditable_candidate():
    text = "3ndi alam ma3 metformin 500 mg"
    result = prepare_arabizi_query(text, protected_terms=["metformin"])

    assert isinstance(result, ArabiziPreparationResult)
    assert result.original == text
    assert result.detected is True
    assert result.arabic_candidate == "عندي ألم مع metformin 500 mg"
    assert {span.text for span in result.protected_spans} == {"metformin", "500 mg"}
    assert [token.original for token in result.tokens if token.status == "converted"] == [
        "3ndi",
        "alam",
        "ma3",
    ]
    assert result.changed is True
    assert result.coverage == pytest.approx(3 / 6)
    assert result.warnings


@pytest.mark.parametrize(
    "text",
    [
        "take metformin 500 mg daily",
        "أشعر بألم اليوم",
        "",
    ],
)
def test_non_arabizi_input_does_not_fabricate_a_candidate(text):
    result = prepare_arabizi_query(text, protected_terms=["metformin"])
    assert result.detected is False
    assert result.arabic_candidate is None
    assert result.changed is False


@pytest.mark.parametrize(
    ("text", "identifiers"),
    [
        ("3ndi G6PD w B12 q8h 5-FU", ("G6PD", "B12", "q8h", "5-FU")),
        ("3ndi g6pd w b12 q8h cyp3a4 5-fu", ("g6pd", "b12", "q8h", "cyp3a4", "5-fu")),
    ],
)
def test_medical_identifiers_are_not_transliterated(text, identifiers):
    result = prepare_arabizi_query(text)
    assert result.detected is True
    assert {span.text for span in result.protected_spans} == set(identifiers)
    assert all(identifier in result.arabic_candidate for identifier in identifiers)


def test_rewrite_validation_accepts_preserved_clinical_content():
    result = validate_query_rewrite(
        "3ndi alam ma3 metformin 500 mg",
        "I have pain while taking metformin 500 mg",
        protected_terms=["metformin"],
    )
    assert isinstance(result, RewriteValidationResult)
    assert result.valid is True
    assert result.missing_protected == []


def test_rewrite_validation_rejects_missing_dose_and_identifier_substrings():
    result = validate_query_rewrite("B12 dose 500 mg", "B123 dose 500", protected_terms=[])
    assert result.valid is False
    assert set(result.missing_protected) == {"B12", "500 mg"}


def test_rewrite_validation_rejects_empty_rewrite():
    result = validate_query_rewrite("3ndi alam", "")
    assert result.valid is False
    assert "empty_rewrite" in result.warnings


def test_arabizi_cli_emits_utf8_json():
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "arabic_nlp_mcp.cli",
            "arabizi",
            "3ndi metformin 500 mg",
            "--protect",
            "metformin",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert json.loads(process.stdout)["arabic_candidate"] == "عندي metformin 500 mg"


@pytest.mark.parametrize(
    "terms",
    [["x" * 257], [f"term-{index}" for index in range(65)]],
)
def test_protected_terms_are_bounded(terms):
    with pytest.raises(ValueError, match="protected_terms"):
        prepare_arabizi_query("3ndi alam", protected_terms=terms)
