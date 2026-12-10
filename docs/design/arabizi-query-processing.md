# Arabizi Query Processing

## Decision

Add a deterministic, dependency-free Arabizi preprocessing layer for Arabic search systems. For the Qiwam RxPrep corpus, English remains the preferred retrieval bridge; this layer supplies an auditable Arabic fallback and protects clinical content during any external rewrite.

The frozen calibration ceiling across 12 answerable families was 0.42 for Arabizi, 0.83 for Arabic, and 0.92 for English. The tool therefore prepares and validates queries; it does not decide answerability or replace retrieval evaluation.

## Scope

- Detect strong Arabizi tokens without classifying ordinary English as Arabizi.
- Preserve the original query.
- Protect clinical terms, doses, units, and medical identifiers.
- Produce one conservative Arabic candidate with token-level audit data.
- Validate that a proposed rewrite preserves protected spans exactly.
- Run locally without a model, network call, or medical ontology.

## Invariants

- Never mutate the original input.
- Never silently alter a protected span.
- Never perform fuzzy drug-name correction.
- Never claim that a transliteration is medically authoritative.
- Return bounded, closed-schema output with explicit warnings.

## Non-goals

- Free-form translation or LLM inference.
- Drug normalization or medical advice.
- Answerability, abstention, or release decisions.
