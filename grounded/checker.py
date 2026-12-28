from __future__ import annotations

from collections import Counter

from .extraction import ClaimExtractor, SentenceClaimExtractor
from .models import CheckReport, ClaimFinding, Evidence, Verdict
from .nli import NliModel
from .qualifiers import explicit_conflict, missing_qualifiers
from .retrieval import HybridRetriever, STOP_WORDS
from .text import tokens


def _lexical_support(claim: str, evidence: str) -> float:
    left = {word for word in tokens(claim) if word not in STOP_WORDS}
    right = {word for word in tokens(evidence) if word not in STOP_WORDS}
    return len(left & right) / max(len(left), 1)


class GroundednessChecker:
    """Claim-level grounding checker with BM25 evidence retrieval and optional NLI.

    When no NLI backend is configured, lexical judgments are deliberately
    conservative: close wording can be supported; related but ambiguous wording
    is inconclusive. Explicit numeric, negation, and qualification conflicts are
    surfaced separately and never silently treated as support.
    """

    def __init__(self, nli: NliModel | None = None, top_k: int = 5,
                 entailment_threshold: float = 0.75, contradiction_threshold: float = 0.75,
                 margin: float = 0.15, embedding_model: str | None = "sentence-transformers/all-MiniLM-L6-v2",
                 claim_extractor: ClaimExtractor | None = None) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not 0 <= entailment_threshold <= 1 or not 0 <= contradiction_threshold <= 1:
            raise ValueError("NLI thresholds must be between 0 and 1")
        if not 0 <= margin <= 1:
            raise ValueError("margin must be between 0 and 1")
        self.nli = nli
        self.retriever = HybridRetriever(embedding_model=embedding_model)
        self.claim_extractor = claim_extractor or SentenceClaimExtractor()
        self.top_k = top_k
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.margin = margin

    def check(self, reference: str, answer: str) -> CheckReport:
        claims = self.claim_extractor.extract(answer)
        findings = tuple(self._check_claim(reference, claim, index) for index, claim in enumerate(claims, 1))
        counts = Counter(f.verdict.value for f in findings)
        for verdict in Verdict:
            counts.setdefault(verdict.value, 0)
        score = (counts[Verdict.SUPPORTED.value] / len(findings)) if findings else None
        status = "no_claims" if not findings else "complete"
        retrieval = "hybrid" if self.retriever.encoder else "bm25"
        method = f"{retrieval}+nli" if self.nli else f"{retrieval}+conservative_rules"
        configuration = {
            "top_k": self.top_k,
            "entailment_threshold": self.entailment_threshold,
            "contradiction_threshold": self.contradiction_threshold,
            "margin": self.margin,
            "claim_extractor": type(self.claim_extractor).__name__,
            "claim_extractor_model": getattr(self.claim_extractor, "model", None),
            "embedding_model": self.retriever.embedding_model,
            "nli_model": getattr(self.nli, "model_path", None),
        }
        return CheckReport(status, findings, score, dict(counts), method, configuration)

    def _check_claim(self, reference: str, claim: str, index: int) -> ClaimFinding:
        evidence = self.retriever.retrieve(reference, claim, self.top_k)
        if not evidence:
            verdict = Verdict.UNSUPPORTED if self.retriever.encoder else Verdict.INCONCLUSIVE
            return ClaimFinding(f"c{index}", claim, verdict, 0.8, (),
                                "No evidence passage was retrieved. Without semantic retrieval, absence of a lexical match is not treated as proof of non-support.",
                                {"retrieval": "no_match", "semantic": "not_run"})

        candidate = evidence[0]
        conflicts = explicit_conflict(claim, candidate.text)
        omissions = missing_qualifiers(claim, candidate.text)
        overlap = max(_lexical_support(claim, item.text) for item in evidence)
        checks = {"retrieval": candidate.retrieval_method, "retrieval_score": f"{candidate.retrieval_score:.3f}",
                  "lexical_overlap": f"{overlap:.3f}"}
        if conflicts:
            checks["explicit_conflict"] = "; ".join(conflicts)
            return ClaimFinding(f"c{index}", claim, Verdict.CONTRADICTED, 0.9, evidence,
                                "The closest evidence conflicts with an explicit value or polarity: " + "; ".join(conflicts) + ".", checks)

        if self.nli:
            close_evidence = tuple(item for item in evidence
                                   if candidate.retrieval_score - item.retrieval_score <= 0.15)
            usable = tuple(item for item in close_evidence
                           if len(tokens(item.text)) + len(tokens(claim)) <= 350)
            if not usable:
                return ClaimFinding(f"c{index}", claim, Verdict.INCONCLUSIVE, 0.5, evidence,
                                    "Retrieved passages are too long for a reliable single-pair NLI check; split them or use a long-context evaluator.",
                                    {**checks, "nli": "skipped_input_too_long"})
            score_pairs = self.nli.predict_many([(item.text, claim) for item in usable])
            entailment_candidates = [(i, score) for i, score in enumerate(score_pairs)
                                     if score.entailment >= self.entailment_threshold and
                                     score.entailment - score.contradiction >= self.margin]
            contradiction_candidates = [(i, score) for i, score in enumerate(score_pairs)
                                        if score.contradiction >= self.contradiction_threshold and
                                        score.contradiction - score.entailment >= self.margin]
            top_score = score_pairs[0]
            checks["nli"] = "; ".join(
                f"{usable[i].start}:{usable[i].end} entailment={score.entailment:.3f}, "
                f"contradiction={score.contradiction:.3f}, neutral={score.neutral:.3f}"
                for i, score in enumerate(score_pairs)
            )
            if entailment_candidates and contradiction_candidates:
                return ClaimFinding(f"c{index}", claim, Verdict.INCONCLUSIVE, 0.5, usable,
                                    "Topical evidence passages disagree: at least one entails the claim and another contradicts it.", checks)
            if contradiction_candidates:
                evidence, contradiction_score = max(contradiction_candidates, key=lambda pair: pair[1].contradiction)
                winning_evidence = usable[evidence]
                return ClaimFinding(f"c{index}", claim, Verdict.CONTRADICTED, contradiction_score.contradiction, (winning_evidence,),
                                    "The NLI model judges the evidence to contradict this claim.", checks)
            if omissions and entailment_candidates:
                positive = max((score.entailment for _, score in entailment_candidates), default=top_score.entailment)
                return ClaimFinding(f"c{index}", claim, Verdict.PARTIALLY_SUPPORTED,
                                    min(0.9, max(0.5, positive)), usable,
                                    "The evidence supports the core statement but adds a qualification omitted by the claim: " +
                                    "; ".join(omissions) + ".", checks)
            if entailment_candidates:
                evidence_index, entailment_score = max(entailment_candidates, key=lambda pair: pair[1].entailment)
                return ClaimFinding(f"c{index}", claim, Verdict.SUPPORTED, entailment_score.entailment, (usable[evidence_index],),
                                    "The NLI model judges the evidence to entail this claim.", checks)
            nli_scores = max(score_pairs, key=lambda score: score.neutral)
            if nli_scores.neutral >= max(score.entailment for score in score_pairs):
                return ClaimFinding(f"c{index}", claim, Verdict.UNSUPPORTED, nli_scores.neutral, usable,
                                    "The evidence does not establish the claim; NLI returned neutral rather than entailment.", checks)
            return ClaimFinding(f"c{index}", claim, Verdict.INCONCLUSIVE, 0.5, usable,
                                "NLI scores did not clear the configured decision thresholds.", checks)

        if omissions and overlap >= 0.5:
            checks["missing_qualifiers"] = "; ".join(omissions)
            return ClaimFinding(f"c{index}", claim, Verdict.PARTIALLY_SUPPORTED, min(0.85, overlap), evidence,
                                "The evidence adds a condition that the answer omits: " + "; ".join(omissions) + ".", checks)
        if overlap >= 0.9 and set(tokens(claim)) <= set(tokens(candidate.text)):
            return ClaimFinding(f"c{index}", claim, Verdict.SUPPORTED, overlap, evidence,
                                "The claim's wording and factual terms are present in the evidence; no explicit conflict was detected.", checks)
        if overlap < 0.25 and (not self.retriever.encoder or candidate.retrieval_score < 0.30):
            return ClaimFinding(f"c{index}", claim, Verdict.UNSUPPORTED, 0.8, evidence,
                                "The retrieved evidence has too little content overlap to support this claim.", checks)
        return ClaimFinding(f"c{index}", claim, Verdict.INCONCLUSIVE, max(0.4, min(0.65, candidate.retrieval_score)), evidence,
                            "The evidence is related, but lexical checks cannot establish semantic entailment.", checks)
