import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run as pipeline
from run import merge_risks
from retrieve import StatuteIndex


class RiskMergeTests(unittest.TestCase):
    def test_uses_most_severe_available_signal(self):
        final, needs_review = merge_risks("Warning", "Safe", "Critical")

        self.assertEqual(final, "Critical")
        self.assertTrue(needs_review)

    def test_does_not_flag_when_available_signals_agree(self):
        final, needs_review = merge_risks("Warning", "Warning", None)

        self.assertEqual(final, "Warning")
        self.assertFalse(needs_review)

    def test_uses_rules_when_other_signals_are_unavailable(self):
        final, needs_review = merge_risks("Safe", None, None)

        self.assertEqual(final, "Safe")
        self.assertFalse(needs_review)

    def test_merge_uses_transparent_score_when_xgb_model_is_unavailable(self):
        stage1 = {
            "doc_id": "fixture",
            "file": "fixture.pdf",
            "n_pages": 1,
            "page_sizes": [],
            "clauses": [
                {
                    "clause_id": "clause_1",
                    "heading": "Payment",
                    "text": "Invoices are payable monthly.",
                    "page": 1,
                    "boxes": [],
                    "type": {"type": "Payment Terms"},
                    "rules": {"rating": "Safe", "fired": []},
                    "risk_model": {"status": "unavailable"},
                    "retrieved": [],
                }
            ],
            "missing": [],
            "sections": {},
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            reports_dir = Path(temporary_directory)
            (reports_dir / "fixture.stage1.json").write_text(
                json.dumps(stage1), encoding="utf-8"
            )
            with patch.object(pipeline, "REPORTS", str(reports_dir)), patch.object(
                pipeline.XGBRiskScorer, "load_if_available", return_value=None
            ):
                pipeline.merge("fixture")
            report = json.loads(
                (reports_dir / "fixture.report.json").read_text(encoding="utf-8")
            )

        self.assertEqual(report["summary"]["risk_score"], 0)
        self.assertEqual(report["summary"]["risk_score_model"], "rules_formula")
        self.assertNotIn("xgb_risk", report["clauses"][0])

    def test_merge_uses_xgb_score_when_a_trained_model_is_available(self):
        stage1 = {
            "doc_id": "fixture",
            "file": "fixture.pdf",
            "n_pages": 1,
            "page_sizes": [],
            "clauses": [
                {
                    "clause_id": "clause_1",
                    "heading": "Payment",
                    "text": "Invoices are payable monthly.",
                    "page": 1,
                    "boxes": [],
                    "type": {"type": "Payment Terms"},
                    "rules": {"rating": "Safe", "fired": []},
                    "risk_model": {"status": "unavailable"},
                    "retrieved": [],
                }
            ],
            "missing": [],
            "sections": {},
        }

        class FakeScorer:
            def score_report(self, report):
                return {
                    "risk_score": 42,
                    "clauses": {"clause_1": {"probabilities": {"Critical": 0.42}}},
                }

        with tempfile.TemporaryDirectory() as temporary_directory:
            reports_dir = Path(temporary_directory)
            (reports_dir / "fixture.stage1.json").write_text(
                json.dumps(stage1), encoding="utf-8"
            )
            with patch.object(pipeline, "REPORTS", str(reports_dir)), patch.object(
                pipeline.XGBRiskScorer,
                "load_if_available",
                return_value=FakeScorer(),
            ):
                pipeline.merge("fixture")
            report = json.loads(
                (reports_dir / "fixture.report.json").read_text(encoding="utf-8")
            )

        self.assertEqual(report["summary"]["risk_score"], 42)
        self.assertEqual(report["summary"]["risk_score_model"], "xgboost")
        self.assertEqual(report["summary"]["rules_formula_score"], 0)
        self.assertIn("xgb_risk", report["clauses"][0])


class StatuteLookupTests(unittest.TestCase):
    def test_find_returns_exact_non_contract_act_section(self):
        index = StatuteIndex(
            [
                {
                    "id": "partnershipact1932-s30",
                    "act": "Partnership Act 1932",
                    "section_no": "30",
                    "text": "Minors admitted to the benefits of partnership.",
                }
            ]
        )

        self.assertEqual(
            index.find("Partnership Act 1932", "30")["id"],
            "partnershipact1932-s30",
        )

    def test_find_does_not_substitute_contract_act_fallback_for_other_act(self):
        index = StatuteIndex(
            [
                {
                    "id": "partnershipact1932-s30",
                    "act": "Partnership Act 1932",
                    "section_no": "30",
                    "text": "Minors admitted to the benefits of partnership.",
                }
            ]
        )

        self.assertIsNone(index.find("Partnership Act 1932", "27"))


if __name__ == "__main__":
    unittest.main()
