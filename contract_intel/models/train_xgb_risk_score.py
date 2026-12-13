"""Train the clause-level XGBoost risk model from labelled reports."""

import argparse
import csv
import json
from pathlib import Path

from train_risk_classifier import (
    LABEL_TO_ID,
    classification_metrics,
    validate_splits,
)
from xgb_risk_score import extract_features


def read_labels(path):
    rows = []
    seen = set()
    with open(path, encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"doc_id", "clause_id", "risk"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{path} must have these columns: " + ", ".join(sorted(required))
            )
        for line_number, row in enumerate(reader, start=2):
            doc_id = (row["doc_id"] or "").strip()
            clause_id = (row["clause_id"] or "").strip()
            risk = (row["risk"] or "").strip().capitalize()
            if not doc_id or not clause_id:
                raise ValueError(f"{path}:{line_number} has an empty identifier.")
            if risk not in LABEL_TO_ID:
                raise ValueError(
                    f"{path}:{line_number} has unsupported risk label {risk!r}."
                )
            key = (doc_id, clause_id)
            if key in seen:
                raise ValueError(f"{path}:{line_number} duplicates clause {key!r}.")
            seen.add(key)
            rows.append({"doc_id": doc_id, "clause_id": clause_id, "risk": risk})
    if not rows:
        raise ValueError(f"{path} contains no labelled clauses.")
    return rows


def load_report_features(rows, reports_dir):
    reports = {}
    features, labels = [], []
    for row in rows:
        if row["doc_id"] not in reports:
            report_path = Path(reports_dir) / f"{row['doc_id']}.report.json"
            if not report_path.is_file():
                raise FileNotFoundError(f"Report not found: {report_path}")
            reports[row["doc_id"]] = json.loads(
                report_path.read_text(encoding="utf-8")
            )
        report = reports[row["doc_id"]]
        clause = next(
            (
                item
                for item in report.get("clauses", [])
                if item.get("clause_id") == row["clause_id"]
            ),
            None,
        )
        if clause is None:
            raise ValueError(
                f"Clause {row['clause_id']} is missing from report {row['doc_id']}."
            )
        missing_count = len(report.get("summary", {}).get("missing_clauses", []))
        features.append(extract_features(clause, missing_count))
        labels.append(row["risk"])
    return features, labels


def train(args):
    import joblib
    from sklearn.feature_extraction import DictVectorizer
    from xgboost import XGBClassifier

    split_rows = [
        read_labels(args.train),
        read_labels(args.validation),
        read_labels(args.test),
    ]
    validate_splits(*split_rows)
    x_train, y_train = load_report_features(split_rows[0], args.reports_dir)
    x_validation, y_validation = load_report_features(
        split_rows[1], args.reports_dir
    )
    x_test, y_test = load_report_features(split_rows[2], args.reports_dir)

    vectorizer = DictVectorizer(sparse=True)
    train_matrix = vectorizer.fit_transform(x_train)
    validation_matrix = vectorizer.transform(x_validation)
    test_matrix = vectorizer.transform(x_test)
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(LABEL_TO_ID),
        eval_metric="mlogloss",
        n_estimators=args.estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=1,
        random_state=42,
    )
    model.fit(train_matrix, [LABEL_TO_ID[label] for label in y_train])

    def evaluate(matrix, labels):
        predicted_ids = model.predict(matrix).astype(int).tolist()
        predicted = [
            next(label for label, index in LABEL_TO_ID.items() if index == item)
            for item in predicted_ids
        ]
        return classification_metrics(labels, predicted)

    validation_metrics = evaluate(validation_matrix, y_validation)
    test_metrics = evaluate(test_matrix, y_test)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(output_dir / "model.json")
    joblib.dump(vectorizer, output_dir / "vectorizer.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(
            {"validation": validation_metrics, "test": test_metrics}, indent=2
        ),
        encoding="utf-8",
    )
    print(json.dumps({"validation": validation_metrics, "test": test_metrics}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--output", default="models/xgb_risk_score")
    parser.add_argument("--estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
