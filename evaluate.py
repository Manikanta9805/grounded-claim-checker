"""Run the labeled regression set in eval_cases.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grounded import GroundednessChecker, Verdict
from grounded.nli import DebertaNli

DEFAULT_CASES_PATH = Path(__file__).resolve().parent / "eval_cases.jsonl"
VERDICT_LABELS: tuple[str, ...] = tuple(verdict.value for verdict in Verdict)
SHORT_LABELS: dict[str, str] = {
    "supported": "supp",
    "partially_supported": "part",
    "contradicted": "cont",
    "unsupported": "unsp",
    "inconclusive": "incl",
}


def load_cases(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation cases file not found: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def compute_metrics(
    pairs: list[tuple[str, str]],
    labels: tuple[str, ...] = VERDICT_LABELS,
) -> dict:
    confusion = {expected: {actual: 0 for actual in labels} for expected in labels}
    for expected, actual in pairs:
        if expected not in confusion:
            raise ValueError(f"Unknown expected verdict: {expected}")
        if actual not in confusion[expected]:
            raise ValueError(f"Unknown actual verdict: {actual}")
        confusion[expected][actual] += 1

    per_verdict: dict[str, dict[str, int | float | None]] = {}
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        fn = sum(confusion[label][other] for other in labels if other != label)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / support if support > 0 else None
        per_verdict[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
            "precision": precision,
            "recall": recall,
        }

    total_claims = len(pairs)
    exact_claims = sum(confusion[label][label] for label in labels)
    return {
        "confusion": confusion,
        "per_verdict": per_verdict,
        "total_claims": total_claims,
        "exact_claims": exact_claims,
        "claim_accuracy": (exact_claims / total_claims) if total_claims else None,
    }


def _fmt_ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def format_metrics(metrics: dict, labels: tuple[str, ...] = VERDICT_LABELS) -> str:
    lines: list[str] = []
    if metrics["total_claims"] == 0:
        lines.append("Claim-level metrics: no aligned claims to score.")
        return "\n".join(lines)

    lines.append(
        f"Claim-level accuracy: {metrics['exact_claims']}/{metrics['total_claims']} "
        f"({_fmt_ratio(metrics['claim_accuracy'])})"
    )
    lines.append("Per-verdict precision/recall:")
    lines.append(f"  {'verdict':<20} {'support':>7} {'tp':>4} {'fp':>4} {'fn':>4} {'prec':>7} {'rec':>7}")
    for label in labels:
        row = metrics["per_verdict"][label]
        lines.append(
            f"  {label:<20} {row['support']:>7} {row['tp']:>4} {row['fp']:>4} {row['fn']:>4} "
            f"{_fmt_ratio(row['precision']):>7} {_fmt_ratio(row['recall']):>7}"
        )

    lines.append("Confusion matrix (rows=expected, cols=actual):")
    corner = "expected \\ actual"
    header = "  " + f"{corner:<20} " + " ".join(f"{SHORT_LABELS.get(label, label[:4]):>5}" for label in labels)
    lines.append(header)
    for expected in labels:
        counts = " ".join(f"{metrics['confusion'][expected][actual]:>5}" for actual in labels)
        lines.append(f"  {expected:<20} {counts}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the groundedness checker on a labeled JSONL set.")
    parser.add_argument("--model", help="Optional local NLI checkpoint path.")
    parser.add_argument("--bm25-only", action="store_true", help="Disable local embedding retrieval.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help="Path to JSONL evaluation cases (default: eval_cases.jsonl next to evaluate.py).",
    )
    args = parser.parse_args(argv)

    try:
        cases = load_cases(args.cases)
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 1

    if not cases:
        print(f"error: no evaluation cases found in {args.cases}")
        return 1

    embedding_model = None if args.bm25_only else "sentence-transformers/all-MiniLM-L6-v2"
    checker = GroundednessChecker(
        nli=DebertaNli(args.model) if args.model else None,
        embedding_model=embedding_model,
    )
    correct = 0
    evaluated = 0
    claim_pairs: list[tuple[str, str]] = []
    claim_count_mismatches = 0

    for case in cases:
        report = checker.check(case["reference"], case["answer"])
        actual = [finding.verdict.value for finding in report.findings]
        expected = case.get("expected_nli", case["expected"]) if args.model else case["expected"]
        passed = actual == expected
        correct += int(passed)
        evaluated += 1
        if len(expected) == len(actual):
            claim_pairs.extend(zip(expected, actual))
        else:
            claim_count_mismatches += 1
        print(f"{'PASS' if passed else 'FAIL'} {case['id']}: expected={expected} actual={actual}")

    print(f"Exact verdict match: {correct}/{evaluated} ({correct / evaluated:.1%})")
    if claim_count_mismatches:
        print(f"Claim count mismatches (excluded from confusion matrix): {claim_count_mismatches}")
    print(format_metrics(compute_metrics(claim_pairs)))
    return 0 if correct == evaluated else 1


if __name__ == "__main__":
    raise SystemExit(main())
