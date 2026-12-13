import unittest
import argparse
import csv
import json
import tempfile
from pathlib import Path

from train_xgb_risk_score import train
from xgb_risk_score import (
    XGBRiskScorer,
    expected_risk_score,
    extract_features,
)


class XGBRiskFeatureTests(unittest.TestCase):
    def test_features_use_report_fields(self):
        features = extract_features(
            {
                "text": "The supplier has unlimited liability.",
                "clause_type": {
                    "type": "Cap On Liability",
                    "confidence": 0.91,
                    "source": "classifier",
                },
                "rules_risk": "Critical",
                "rules_fired": [{"rule": "unlimited_liability_or_indemnity"}],
                "citation_details": [{"id": "contract_act_73"}],
            },
            missing_clause_count=2,
        )

        self.assertEqual(features["clause_type"], "Cap On Liability")
        self.assertEqual(features["rule_count"], 1)
        self.assertEqual(features["keyword_liability"], 1)
        self.assertEqual(features["missing_standard_clause_count"], 2)

    def test_score_uses_probabilities_and_capped_missing_penalty(self):
        score = expected_risk_score([[0.5, 0.25, 0.25]], missing_clause_count=3)

        self.assertEqual(score, 75)

    def test_saved_model_returns_probability_and_shap_explanations(self):
        import joblib
        from sklearn.feature_extraction import DictVectorizer
        from xgboost import XGBClassifier

        training_clauses = [
            {"text": "Unlimited liability and indemnity.", "rules_risk": "Critical"},
            {"text": "Unlimited supplier indemnity.", "rules_risk": "Critical"},
            {"text": "The parties may terminate with notice.", "rules_risk": "Warning"},
            {"text": "Either party can terminate on notice.", "rules_risk": "Warning"},
            {"text": "Payment is due within thirty days.", "rules_risk": "Safe"},
            {"text": "Invoices are payable monthly.", "rules_risk": "Safe"},
        ]
        features = [extract_features(clause) for clause in training_clauses]
        labels = [0, 0, 1, 1, 2, 2]
        vectorizer = DictVectorizer()
        matrix = vectorizer.fit_transform(features)
        model = XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=2,
            max_depth=2,
            n_jobs=1,
            eval_metric="mlogloss",
            tree_method="hist",
        )
        model.fit(matrix, labels)

        with tempfile.TemporaryDirectory() as temporary_directory:
            model_dir = Path(temporary_directory)
            model.save_model(model_dir / "model.json")
            joblib.dump(vectorizer, model_dir / "vectorizer.joblib")
            scorer = XGBRiskScorer.load_if_available(model_dir)
            self.assertIsNotNone(scorer)
            report = {
                "summary": {"missing_clauses": []},
                "clauses": [
                    {
                        "clause_id": "clause_1",
                        "text": "Unlimited liability and indemnity.",
                        "rules_risk": "Critical",
                    }
                ],
            }

            result = scorer.score_report(report)

        self.assertGreaterEqual(result["risk_score"], 0)
        self.assertLessEqual(result["risk_score"], 100)
        self.assertIn("Critical", result["clauses"]["clause_1"]["probabilities"])
        self.assertIn("critical_factors", result["clauses"]["clause_1"])

    def test_training_writes_model_and_held_out_metrics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reports_dir = root / "reports"
            reports_dir.mkdir()
            split_paths = {}
            for split, labels in {
                "train": ["Critical", "Warning", "Safe"],
                "validation": ["Warning"],
                "test": ["Critical"],
            }.items():
                csv_path = root / f"{split}.csv"
                split_paths[split] = csv_path
                with csv_path.open("w", encoding="utf-8", newline="") as output:
                    writer = csv.DictWriter(
                        output, fieldnames=["doc_id", "clause_id", "risk"]
                    )
                    writer.writeheader()
                    for index, risk in enumerate(labels):
                        doc_id = f"{split}_{index}"
                        writer.writerow(
                            {"doc_id": doc_id, "clause_id": "clause_1", "risk": risk}
                        )
                        (reports_dir / f"{doc_id}.report.json").write_text(
                            json.dumps(
                                {
                                    "summary": {"missing_clauses": []},
                                    "clauses": [
                                        {
                                            "clause_id": "clause_1",
                                            "text": f"{risk} example clause",
                                            "rules_risk": risk,
                                        }
                                    ],
                                }
                            ),
                            encoding="utf-8",
                        )

            output_dir = root / "model"
            train(
                argparse.Namespace(
                    train=str(split_paths["train"]),
                    validation=str(split_paths["validation"]),
                    test=str(split_paths["test"]),
                    reports_dir=str(reports_dir),
                    output=str(output_dir),
                    estimators=2,
                    max_depth=1,
                    learning_rate=0.1,
                )
            )

            self.assertTrue((output_dir / "model.json").is_file())
            self.assertTrue((output_dir / "vectorizer.joblib").is_file())
            metrics = json.loads(
                (output_dir / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metrics["test"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
