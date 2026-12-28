"""Command line entry point for the groundedness checker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grounded import GroundednessChecker
from grounded.extraction import OpenAICompatibleClaimExtractor, SentenceClaimExtractor
from grounded.nli import DebertaNli


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate answer claims against a reference document.")
    parser.add_argument("--reference", help="Reference text. Use --reference-file for longer text.")
    parser.add_argument("--reference-file", type=Path, help="UTF-8 reference file.")
    parser.add_argument("--answer", help="Generated answer. Use --answer-file for longer text.")
    parser.add_argument("--answer-file", type=Path, help="UTF-8 answer file.")
    parser.add_argument("--backend", choices=("rules", "nli"), default="rules")
    parser.add_argument("--claim-extractor", choices=("sentence", "llm"), default="sentence")
    parser.add_argument("--model", help="Local NLI checkpoint path (required with --backend nli).")
    parser.add_argument("--bm25-only", action="store_true", help="Disable local embedding retrieval and use lexical retrieval only.")
    parser.add_argument("--device", default="cpu", help="Torch device for NLI model, e.g. cpu or cuda.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of evidence passages considered per claim.")
    parser.add_argument("--entailment-threshold", type=float, default=0.75)
    parser.add_argument("--contradiction-threshold", type=float, default=0.75)
    args = parser.parse_args()

    if bool(args.reference) == bool(args.reference_file):
        parser.error("provide exactly one of --reference or --reference-file")
    if bool(args.answer) == bool(args.answer_file):
        parser.error("provide exactly one of --answer or --answer-file")
    reference = args.reference_file.read_text(encoding="utf-8") if args.reference_file else args.reference
    answer = args.answer_file.read_text(encoding="utf-8") if args.answer_file else args.answer
    nli = None
    if args.backend == "nli":
        if not args.model:
            parser.error("--model is required with --backend nli")
        nli = DebertaNli(args.model, device=args.device)
    try:
        extractor = OpenAICompatibleClaimExtractor() if args.claim_extractor == "llm" else SentenceClaimExtractor()
        report = GroundednessChecker(nli=nli, top_k=args.top_k,
                                     entailment_threshold=args.entailment_threshold,
                                     contradiction_threshold=args.contradiction_threshold,
                                     embedding_model=None if args.bm25_only else "sentence-transformers/all-MiniLM-L6-v2",
                                     claim_extractor=extractor).check(reference, answer)
    except (RuntimeError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
