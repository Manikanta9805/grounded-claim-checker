from __future__ import annotations

import re
from dataclasses import dataclass


TOKEN_PATTERN = re.compile(r"(?u)\b[\w]+(?:['’][\w]+)?\b")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[\"'“‘(\[]?[A-Z0-9])|\n+")
CLAUSE_PATTERN = re.compile(r"\s*[;]\s*|\s+(?:but|whereas)\s+", re.IGNORECASE)


@dataclass(frozen=True)
class TextUnit:
    text: str
    start: int
    end: int


def tokens(text: str) -> list[str]:
    return [match.group(0).casefold().replace("’", "'") for match in TOKEN_PATTERN.finditer(text)]


def split_reference(text: str) -> list[TextUnit]:
    """Split reference into sentence-like evidence units while preserving offsets."""
    units: list[TextUnit] = []
    for match in re.finditer(r"[^\n.!?]+(?:[.!?]+|$)|[^\n]+$", text):
        raw = match.group(0)
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip())
        if right > left:
            start, end = match.start() + left, match.start() + right
            units.append(TextUnit(text[start:end], start, end))
    return units


def split_claims(answer: str) -> list[str]:
    """Extract sentence and adversative claims; preserve conjunctions conservatively.

    `and` is deliberately not split because it often joins a single fact (for
    example, a product and its packaging). Deployments needing atomic extraction
    should provide an LLM or domain-specific ClaimExtractor implementation.
    """
    claims: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer.strip()):
        for piece in CLAUSE_PATTERN.split(sentence):
            claim = piece.strip(" \t\r\n\"'“”‘’()[]")
            if claim and tokens(claim):
                claims.append(claim)
    return claims
