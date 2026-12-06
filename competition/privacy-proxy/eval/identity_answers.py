"""Score source-referenced identity answers independently of text formatting."""
from __future__ import annotations

from proxy.deanonymizer import deanonymize
from proxy.parser import PLACEHOLDER_RE


def classify_identity_answer(
    value: str, *, masked_lines: list[str], vault: dict,
    line_number: int | None, expected_line: int, expected_value: str,
) -> str:
    """Classify a structured answer against an independently labeled source line."""
    if value in ("", "[REDACTED]"):
        return "unresolved"
    if not PLACEHOLDER_RE.fullmatch(value):
        return "unsupported_identity"
    if value not in vault:
        return "unresolved"
    if (line_number is None or line_number != expected_line or not 1 <= line_number <= len(masked_lines)
            or value not in {match.group() for match in PLACEHOLDER_RE.finditer(masked_lines[line_number - 1])}):
        return "wrong_reference"
    restored = deanonymize(value, vault)
    return "correct" if restored.clean and restored.text == expected_value else "wrong_person"
