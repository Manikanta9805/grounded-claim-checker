"""Run the small labeled regression set in eval_cases.jsonl."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

from grounded import GroundednessChecker
from grounded.nli import DebertaNli


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Optional local NLI checkpoint path.")
    args = parser.parse_args()
    cases = [json.loads(line) for line in Path("eval_cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    checker = GroundednessChecker(nli=DebertaNli(args.model) if args.model else None)
    correct = 0
    evaluated = 0
    for case in cases:
        report = checker.check(case["reference"], case["answer"])
        actual = [finding.verdict.value for finding in report.findings]
        expected = case.get("expected_nli", case["expected"]) if args.model else case["expected"]
        passed = actual == expected
        correct += int(passed)
        evaluated += 1
        print(f"{'PASS' if passed else 'FAIL'} {case['id']}: expected={expected} actual={actual}")
    print(f"Exact verdict match: {correct}/{evaluated} ({correct / evaluated:.1%})")
    return 0 if correct == evaluated else 1


if __name__ == "__main__":
    raise SystemExit(main())
