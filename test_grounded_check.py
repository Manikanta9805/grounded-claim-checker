import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from io import StringIO
from contextlib import redirect_stdout
import json

import evaluate
from grounded import GroundednessChecker, Verdict
from grounded.nli import NliScores
from grounded.extraction import OpenAICompatibleClaimExtractor


class TwoClaimExtractor:
    def extract(self, answer):
        return ["Claim one.", "Claim two."] if answer else []


class ConflictingNli:
    def predict_many(self, pairs):
        result = []
        for premise, _ in pairs:
            if "20 days" in premise:
                result.append(NliScores(0.96, 0.01, 0.03))
            elif "10 days" in premise:
                result.append(NliScores(0.01, 0.96, 0.03))
            else:
                result.append(NliScores(0.01, 0.01, 0.98))
        return result

    def predict(self, premise, hypothesis):
        return self.predict_many([(premise, hypothesis)])[0]


class GroundednessTests(unittest.TestCase):
    def setUp(self):
        # Keep unit tests independent of optional models and machine-local caches.
        self.checker = GroundednessChecker(embedding_model=None)

    def test_supported_unsupported_and_partial_with_evidence(self):
        report = self.checker.check(
            "Approved refunds are issued within 7 business days after approval. Returns are accepted within 30 days.",
            "Returns are accepted within 30 days. Refunds are issued within 7 business days.",
        )
        self.assertEqual([item.verdict for item in report.findings],
                         [Verdict.SUPPORTED, Verdict.PARTIALLY_SUPPORTED])
        self.assertTrue(all(item.evidence for item in report.findings))
        self.assertEqual(report.faithfulness, 0.5)

    def test_contradiction_unsupported_and_empty_answer(self):
        report = self.checker.check(
            "Opened electronics are not eligible for return. Returns are accepted within 30 days.",
            "Opened electronics are eligible for return. The company offers free overnight shipping.",
        )
        self.assertEqual([item.verdict for item in report.findings],
                         [Verdict.CONTRADICTED, Verdict.UNSUPPORTED])
        empty = self.checker.check("Reference text.", "")
        self.assertEqual(empty.status, "no_claims")
        self.assertIsNone(empty.faithfulness)

    def test_custom_claim_extractor_is_recorded_in_configuration(self):
        checker = GroundednessChecker(embedding_model=None, claim_extractor=TwoClaimExtractor())
        report = checker.check("Claim one is supported. Claim two is not.", "nonempty")
        self.assertEqual(len(report.findings), 2)
        self.assertEqual(report.configuration["claim_extractor"], "TwoClaimExtractor")

    def test_conflicting_relevant_passages_are_inconclusive(self):
        checker = GroundednessChecker(nli=ConflictingNli(), embedding_model=None)
        report = checker.check(
            "Employees receive 20 days of annual leave. Employees receive 10 days of annual leave.",
            "Employees receive annual leave.",
        )
        self.assertEqual(report.findings[0].verdict, Verdict.INCONCLUSIVE)

    def test_llm_claim_extractor_validates_verbatim_json_claims(self):
        answer = "Customers may return eligible products. Refunds are issued after approval."
        payload = {"choices": [{"message": {"content": json.dumps({"claims": [
            "Customers may return eligible products", "Refunds are issued after approval"
        ]})}}]}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(payload).encode("utf-8")

        extractor = OpenAICompatibleClaimExtractor(api_key="test-key", model="test-model")
        with patch("grounded.extraction.urllib.request.urlopen", return_value=Response()):
            self.assertEqual(extractor.extract(answer), [
                "Customers may return eligible products", "Refunds are issued after approval"
            ])

    def test_evaluate_default_cases_path_is_script_relative(self):
        expected = Path(evaluate.__file__).resolve().parent / "eval_cases.jsonl"
        self.assertEqual(evaluate.DEFAULT_CASES_PATH, expected)
        self.assertTrue(evaluate.DEFAULT_CASES_PATH.is_file())

    def test_evaluate_empty_cases_guard(self):
        with TemporaryDirectory() as tmpdir:
            empty_path = Path(tmpdir) / "empty.jsonl"
            empty_path.write_text("\n  \n", encoding="utf-8")
            output = StringIO()
            with redirect_stdout(output):
                code = evaluate.main(["--bm25-only", "--cases", str(empty_path)])
        self.assertEqual(code, 1)
        self.assertIn("no evaluation cases found", output.getvalue())

    def test_evaluate_compute_metrics_precision_recall_and_confusion(self):
        pairs = [
            ("supported", "supported"),
            ("supported", "contradicted"),
            ("contradicted", "contradicted"),
            ("unsupported", "unsupported"),
        ]
        metrics = evaluate.compute_metrics(pairs)
        self.assertEqual(metrics["total_claims"], 4)
        self.assertEqual(metrics["exact_claims"], 3)
        self.assertEqual(metrics["per_verdict"]["supported"]["precision"], 1.0)
        self.assertEqual(metrics["per_verdict"]["supported"]["recall"], 0.5)
        self.assertEqual(metrics["per_verdict"]["contradicted"]["precision"], 0.5)
        self.assertEqual(metrics["per_verdict"]["contradicted"]["recall"], 1.0)
        self.assertIsNone(metrics["per_verdict"]["inconclusive"]["precision"])
        self.assertIsNone(metrics["per_verdict"]["inconclusive"]["recall"])
        self.assertEqual(metrics["confusion"]["supported"]["contradicted"], 1)
        rendered = evaluate.format_metrics(metrics)
        self.assertIn("Per-verdict precision/recall:", rendered)
        self.assertIn("Confusion matrix", rendered)

    def test_evaluate_reports_claim_count_mismatch(self):
        with TemporaryDirectory() as tmpdir:
            cases_path = Path(tmpdir) / "mismatch.jsonl"
            cases_path.write_text(
                json.dumps({
                    "id": "mismatch",
                    "reference": "Returns take 30 days.",
                    "answer": "Returns take 30 days.",
                    "expected": ["supported", "unsupported"],
                }) + "\n",
                encoding="utf-8",
            )
            output = StringIO()
            with redirect_stdout(output):
                code = evaluate.main(["--bm25-only", "--cases", str(cases_path)])
        self.assertEqual(code, 1)
        self.assertIn("Claim count mismatches", output.getvalue())
        self.assertIn("no aligned claims", output.getvalue())


if __name__ == "__main__":
    unittest.main()
