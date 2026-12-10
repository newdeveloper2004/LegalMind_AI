import csv
import tempfile
import unittest
from pathlib import Path

from train_risk_classifier import classification_metrics, read_rows, validate_splits


class RiskDatasetTests(unittest.TestCase):
    def test_reads_supported_risk_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output, fieldnames=["doc_id", "clause_id", "text", "risk"]
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "doc_id": "d1",
                        "clause_id": "c1",
                        "text": "Liability is capped.",
                        "risk": "Safe",
                    }
                )

            rows = read_rows(path)

            self.assertEqual(rows[0]["risk"], "Safe")

    def test_rejects_contract_leakage_across_splits(self):
        row = {"doc_id": "same-contract", "risk": "Safe"}

        with self.assertRaisesRegex(ValueError, "exactly one data split"):
            validate_splits([row], [dict(row)], [{"doc_id": "test", "risk": "Safe"}])

    def test_reports_macro_f1_and_confusion_matrix(self):
        result = classification_metrics(
            ["Critical", "Warning", "Safe"],
            ["Critical", "Safe", "Safe"],
        )

        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertEqual(result["confusion_matrix"][1][2], 1)


if __name__ == "__main__":
    unittest.main()
