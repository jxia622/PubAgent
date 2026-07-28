from __future__ import annotations

import re
from dataclasses import dataclass


REFERENCE_HEADING = (
    r"(?:references?|reference\s+(?:list|section)|list\s+of\s+references|"
    r"references?\s+cited|cited\s+references|references\s+and\s+notes|"
    r"notes\s+and\s+references|sources\s+and\s+references|bibliograph(?:y|ies)|"
    r"works?\s+cited|literature\s+cited|cited\s+literature)"
)
REFERENCE_HEADING_LINE = re.compile(
    rf"^\s*(?:\d+(?:\.\d+)*[.)]?\s+)?(?P<heading>{REFERENCE_HEADING})\s*[:.]?\s*$",
    flags=re.IGNORECASE,
)
FLAT_REFERENCE_HEADING = re.compile(
    rf"(?P<prefix>^|(?<=[.!?])\s+)(?P<heading>{REFERENCE_HEADING})"
    r"\s*(?=(?:\[\d+\]|\d+[.)]\s+|[A-Z][A-Za-z'’-]+(?:\s+[A-Z]\.|\s*,|\s+et\s+al\.)))",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ReferenceTrimResult:
    text: str
    removed: bool
    heading: str | None = None
    removed_character_count: int = 0


def trim_reference_section(text: str) -> ReferenceTrimResult:
    if not text:
        return ReferenceTrimResult(text=text, removed=False)

    line_chunks = text.splitlines(keepends=True)
    lines = [line.rstrip("\r\n") for line in line_chunks]
    offsets: list[int] = []
    offset = 0
    for chunk in line_chunks:
        offsets.append(offset)
        offset += len(chunk)

    for index in range(len(lines) - 1, -1, -1):
        match = REFERENCE_HEADING_LINE.fullmatch(lines[index])
        if match:
            return _trim_at(text, offsets[index], match.group("heading"))

    flat_matches = list(FLAT_REFERENCE_HEADING.finditer(text))
    if flat_matches:
        match = flat_matches[-1]
        return _trim_at(text, match.start("heading"), match.group("heading"))
    return ReferenceTrimResult(text=text, removed=False)


def _trim_at(text: str, start: int, heading: str) -> ReferenceTrimResult:
    trimmed = text[:start].rstrip()
    return ReferenceTrimResult(
        text=trimmed,
        removed=True,
        heading=" ".join(heading.split()),
        removed_character_count=len(text) - len(trimmed),
    )
