"""Deterministic Arabizi query analysis and protected rewrite validation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import cast

from .common import MAX_PROTECTED_TERM_LENGTH, MAX_PROTECTED_TERMS, validate_text
from .models import (
    ArabiziPreparationResult,
    ArabiziToken,
    ArabiziTokenStatus,
    ProtectedKind,
    ProtectedSpan,
    RewriteValidationResult,
)

_TOKEN_RE = re.compile(r"\S+")
_STRONG_ARABIZI_RE = re.compile(r"(?i)^(?=.*[a-z])(?=.*[2356789])[a-z0-9]+$")
_DOSE_RE = re.compile(
    r"(?<!\w)\d+(?:\.\d+)?\s*(?:mcg|mg|kg|mmol|mol|ml|iu|g|l)(?!\w)|"
    r"(?<!\w)\d+(?:\.\d+)?\s*%",
    re.IGNORECASE,
)
_MEDICAL_IDENTIFIER_RE = re.compile(
    r"(?<!\w)(?:[A-Z]+\d+[A-Z0-9-]*|\d+-[A-Z]{2,}|"
    r"(?i:b\d+|g\d+pd|cyp\d+[a-z0-9]*|q\d+h|\d+-fu))(?!\w)"
)
_LEXICON = {
    "3ndi": "عندي",
    "alam": "ألم",
    "ma3": "مع",
    "wesh": "وش",
    "esh": "ايش",
    "lesh": "ليش",
    "fe": "في",
    "fi": "في",
    "min": "من",
    "mush": "مو",
    "mo": "مو",
    "aby": "أبي",
    "abgha": "أبغى",
    "marra": "مرة",
    "kef": "كيف",
    "shlon": "شلون",
    "hal": "هل",
}
_DIGRAPHS = {"sh": "ش", "kh": "خ", "gh": "غ", "th": "ث", "dh": "ذ", "ch": "تش"}
_CHAR_MAP = {
    "2": "ء", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "غ", "9": "ص",
    "a": "ا", "b": "ب", "d": "د", "f": "ف", "g": "ج", "h": "ه", "i": "ي",
    "j": "ج", "k": "ك", "l": "ل", "m": "م", "n": "ن", "o": "و", "q": "ق",
    "r": "ر", "s": "س", "t": "ت", "u": "و", "w": "و", "x": "كس", "y": "ي",
    "z": "ز",
}


def _validate_protected_terms(protected_terms: Sequence[str] | None) -> list[str]:
    if protected_terms is None:
        return []
    if isinstance(protected_terms, (str, bytes)):
        raise TypeError("protected_terms must be a sequence of strings")
    terms = list(protected_terms)
    if len(terms) > MAX_PROTECTED_TERMS:
        raise ValueError(f"protected_terms must contain at most {MAX_PROTECTED_TERMS} items")
    if any(isinstance(term, str) and len(term) > MAX_PROTECTED_TERM_LENGTH for term in terms):
        raise ValueError(
            f"protected_terms items must contain at most {MAX_PROTECTED_TERM_LENGTH} characters"
        )
    if any(not isinstance(term, str) for term in terms):
        raise TypeError("protected_terms must contain only strings")
    return [term for term in terms if term]


def _overlaps(start: int, end: int, spans: list[ProtectedSpan]) -> bool:
    return any(start < span.end and end > span.start for span in spans)


def _protected_spans(text: str, protected_terms: Sequence[str] | None) -> list[ProtectedSpan]:
    spans: list[ProtectedSpan] = []
    for term in _validate_protected_terms(protected_terms):
        escaped = re.escape(term).replace(r"\ ", r"\s+")
        pattern = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
        for match in pattern.finditer(text):
            if not _overlaps(match.start(), match.end(), spans):
                spans.append(ProtectedSpan(text=match.group(), start=match.start(), end=match.end(), kind="protected_term"))
    for pattern, kind in ((_DOSE_RE, "number_unit"), (_MEDICAL_IDENTIFIER_RE, "medical_identifier")):
        for match in pattern.finditer(text):
            if not _overlaps(match.start(), match.end(), spans):
                spans.append(ProtectedSpan(text=match.group(), start=match.start(), end=match.end(), kind=cast(ProtectedKind, kind)))
    return sorted(spans, key=lambda span: (span.start, span.end))


def _transliterate(token: str) -> str:
    lower = token.lower()
    if lower in _LEXICON:
        return _LEXICON[lower]
    output: list[str] = []
    index = 0
    while index < len(lower):
        pair = lower[index : index + 2]
        if pair in _DIGRAPHS:
            output.append(_DIGRAPHS[pair])
            index += 2
            continue
        output.append(_CHAR_MAP.get(lower[index], lower[index]))
        index += 1
    return "".join(output)


def _is_protected(start: int, end: int, spans: list[ProtectedSpan]) -> bool:
    return _overlaps(start, end, spans)


def prepare_arabizi_query(
    text: str, protected_terms: Sequence[str] | None = None
) -> ArabiziPreparationResult:
    """Detect and conservatively transliterate Arabizi while preserving clinical spans."""
    original = validate_text(text)
    spans = _protected_spans(original, protected_terms)
    matches = list(_TOKEN_RE.finditer(original))
    unprotected = [m for m in matches if not _is_protected(m.start(), m.end(), spans)]
    strong_count = sum(bool(_STRONG_ARABIZI_RE.fullmatch(m.group())) for m in unprotected)
    lexical_count = sum(m.group().lower() in _LEXICON for m in unprotected)
    detected = strong_count > 0 or lexical_count >= 2

    tokens: list[ArabiziToken] = []
    replacements: list[tuple[int, int, str]] = []
    for match in matches:
        status: ArabiziTokenStatus
        converted: str
        value = match.group()
        if _is_protected(match.start(), match.end(), spans):
            status, converted = "protected", value
        elif detected and (_STRONG_ARABIZI_RE.fullmatch(value) or value.lower() in _LEXICON):
            status, converted = "converted", _transliterate(value)
            replacements.append((match.start(), match.end(), converted))
        else:
            status, converted = "unchanged", value
        tokens.append(ArabiziToken(original=value, converted=converted, start=match.start(), end=match.end(), status=status))

    candidate: str | None = None
    if detected:
        pieces: list[str] = []
        cursor = 0
        for start, end, replacement in replacements:
            pieces.extend((original[cursor:start], replacement))
            cursor = end
        pieces.append(original[cursor:])
        candidate = "".join(pieces)

    warnings = ["conservative_transliteration_requires_retrieval_validation"] if detected else []
    return ArabiziPreparationResult(
        original=original,
        detected=detected,
        arabic_candidate=candidate,
        tokens=tokens,
        protected_spans=spans,
        coverage=(len(replacements) / len(matches)) if matches else 0.0,
        changed=bool(replacements),
        warnings=warnings,
    )


def _contains_exact(text: str, value: str) -> bool:
    escaped = re.escape(value).replace(r"\ ", r"\s+")
    return re.search(rf"(?<!\w){escaped}(?!\w)", text, re.IGNORECASE) is not None


def validate_query_rewrite(
    original: str,
    rewritten: str,
    protected_terms: Sequence[str] | None = None,
) -> RewriteValidationResult:
    """Check that a proposed rewrite preserves clinical spans exactly."""
    source = validate_text(original)
    candidate = validate_text(rewritten)
    spans = _protected_spans(source, protected_terms)
    missing = [span.text for span in spans if not _contains_exact(candidate, span.text)]
    warnings: list[str] = []
    if not candidate.strip():
        warnings.append("empty_rewrite")
    if missing:
        warnings.append("protected_content_missing")
    return RewriteValidationResult(
        original=source,
        rewritten=candidate,
        valid=bool(candidate.strip()) and not missing,
        protected_spans=spans,
        missing_protected=missing,
        warnings=warnings,
    )
