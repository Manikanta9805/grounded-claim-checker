from __future__ import annotations

import re

from .text import tokens


CONDITION_PATTERNS = (
    re.compile(r"\b(?:only\s+)?(?:if|when|unless|after|before|once|until|provided\s+that)\b[^,.;]*", re.I),
    re.compile(r"\bsubject\s+to\b[^,.;]*", re.I),
    re.compile(r"\b(?:eligible|approved|authorized|required|permitted|prohibited)(?:\s+\w+){0,1}", re.I),
)
NEGATION = {"not", "no", "never", "without", "cannot", "can't", "won't", "doesn't", "isn't", "aren't", "mustn't"}
NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def qualifiers(text: str) -> list[str]:
    found: list[str] = []
    for pattern in CONDITION_PATTERNS:
        found.extend(m.group(0).strip() for m in pattern.finditer(text))
    # A stable order and de-duplication make results deterministic.
    return list(dict.fromkeys(found))


def missing_qualifiers(claim: str, evidence: str) -> list[str]:
    aliases = {"approved": "approve", "approval": "approve", "approving": "approve",
               "eligible": "eligibility", "eligibility": "eligibility"}
    claim_terms = {aliases.get(token, token) for token in tokens(claim)}
    missing = []
    for phrase in qualifiers(evidence):
        phrase_terms = {aliases.get(token, token) for token in tokens(phrase)}
        if phrase_terms and not phrase_terms <= claim_terms:
            missing.append(phrase)
    return missing


def explicit_conflict(claim: str, evidence: str) -> list[str]:
    details = []
    claim_numbers, evidence_numbers = set(NUMBER.findall(claim)), set(NUMBER.findall(evidence))
    if claim_numbers and evidence_numbers and claim_numbers.isdisjoint(evidence_numbers):
        details.append(f"numeric values differ ({sorted(claim_numbers)} vs {sorted(evidence_numbers)})")
    anchors = {"delivery", "purchase", "shipment", "order", "receipt", "approval", "inspection", "authorization"}
    claim_anchors = set(tokens(claim)) & anchors
    evidence_anchors = set(tokens(evidence)) & anchors
    if claim_anchors and evidence_anchors and claim_anchors.isdisjoint(evidence_anchors):
        if claim_numbers & evidence_numbers:
            details.append(f"time anchor differs ({sorted(claim_anchors)} vs {sorted(evidence_anchors)})")
    claim_neg, evidence_neg = bool(set(tokens(claim)) & NEGATION), bool(set(tokens(evidence)) & NEGATION)
    if claim_neg != evidence_neg:
        details.append("negation polarity differs")
    return details
