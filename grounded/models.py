from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum


class Verdict(StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Evidence:
    source_id: str
    start: int
    end: int
    text: str
    retrieval_score: float
    retrieval_method: str = "bm25"


@dataclass(frozen=True)
class ClaimFinding:
    claim_id: str
    claim: str
    verdict: Verdict
    confidence: float
    evidence: tuple[Evidence, ...]
    explanation: str
    checks: dict[str, str]

    def to_dict(self) -> dict:
        value = asdict(self)
        value["verdict"] = self.verdict.value
        return value


@dataclass(frozen=True)
class CheckReport:
    status: str
    findings: tuple[ClaimFinding, ...]
    faithfulness: float | None
    summary: dict[str, int]
    method: str
    configuration: dict

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "claims": [finding.to_dict() for finding in self.findings],
            "faithfulness": self.faithfulness,
            "summary": self.summary,
            "method": self.method,
            "configuration": self.configuration,
        }
