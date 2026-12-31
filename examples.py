"""Run a compact set of groundedness examples."""

import json

from grounded import GroundednessChecker


EXAMPLES = [
    ("supported", "Customers may return unused items within 30 days of delivery.",
     "Customers may return unused items within 30 days of delivery."),
    ("unsupported", "Customers may return unused items within 30 days of delivery.",
     "The company offers free overnight shipping."),
    ("partially supported", "Refunds are issued within 7 business days after approval.",
     "Refunds are issued within 7 business days."),
    ("contradicted", "Opened electronics are not eligible for return.",
     "Opened electronics are eligible for return."),
    ("loose paraphrase omitting conditions (hybrid rules: inconclusive, BM25-only: unsupported)",
     "Customers may return unused items within 30 days of delivery.",
     "Buyers get a month to send back products."),
]


if __name__ == "__main__":
    checker = GroundednessChecker()
    for name, reference, answer in EXAMPLES:
        report = checker.check(reference, answer).to_dict()
        print(f"{name}: {report['claims'][0]['verdict']}")
        print(json.dumps(report, indent=2, ensure_ascii=False))
