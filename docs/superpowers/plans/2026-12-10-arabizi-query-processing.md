# Arabizi Query Processing Implementation Plan

1. Add failing tests for mixed Arabizi/clinical queries, Arabic-only and English-only inputs, doses, units, and identifiers; implement deterministic analysis and conservative transliteration.
2. Add failing tests for protected rewrite validation, including exact token boundaries; implement the validator.
3. Add MCP and CLI contract tests; expose both operations, update documentation, and run focused plus full verification.

Acceptance requires preserving originals and protected spans, no network/model dependency, closed MCP schemas, and all existing tests remaining green.
