"""Train a three-class LegalBERT risk model from document-separated CSV splits."""

import argparse
import csv
import json
import random
from pathlib import Path


LABEL_TO_ID = {"Critical": 0, "Warning": 1, "Safe": 2}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
REQUIRED_COLUMNS = {"doc_id", "clause_id", "text", "risk"}


def read_rows(path):
    rows = []
    seen = set()
    with open(path, encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(
                f"{path} must have these columns: "
                + ", ".join(sorted(REQUIRED_COLUMNS))
            )
        for line_number, row in enumerate(reader, start=2):
            doc_id = (row["doc_id"] or "").strip()
            clause_id = (row["clause_id"] or "").strip()
            text = (row["text"] or "").strip()
            risk = (row["risk"] or "").strip().capitalize()
            key = (doc_id, clause_id)
            if not doc_id or not clause_id or not text:
                raise ValueError(f"{path}:{line_number} has an empty required value.")
            if risk not in LABEL_TO_ID:
                raise ValueError(
                    f"{path}:{line_number} has unsupported risk label {risk!r}."
                )
            if key in seen:
                raise ValueError(f"{path}:{line_number} duplicates clause {key!r}.")
            seen.add(key)
            rows.append(
                {
                    "doc_id": doc_id,
                    "clause_id": clause_id,
                    "text": text,
                    "risk": risk,
                }
            )
    if not rows:
        raise ValueError(f"{path} contains no labelled clauses.")
    return rows


def validate_splits(train_rows, validation_rows, test_rows):
    split_docs = [
        {row["doc_id"] for row in rows}
        for rows in (train_rows, validation_rows, test_rows)
    ]
    if split_docs[0] & split_docs[1] or split_docs[0] & split_docs[2] or split_docs[1] & split_docs[2]:
        raise ValueError("A contract document must belong to exactly one data split.")
    missing = set(LABEL_TO_ID) - {row["risk"] for row in train_rows}
    if missing:
        raise ValueError(
            "The training split must include every risk class; missing: "
            + ", ".join(sorted(missing))
        )


def classification_metrics(actual, predicted):
    confusion = [[0 for _ in LABEL_TO_ID] for _ in LABEL_TO_ID]
    for expected, result in zip(actual, predicted):
        confusion[LABEL_TO_ID[expected]][LABEL_TO_ID[result]] += 1
    total = max(1, len(actual))
    f1_scores = []
    for index in range(len(LABEL_TO_ID)):
        true_positive = confusion[index][index]
        false_positive = sum(confusion[row][index] for row in range(len(LABEL_TO_ID)) if row != index)
        false_negative = sum(confusion[index][column] for column in range(len(LABEL_TO_ID)) if column != index)
        denominator = 2 * true_positive + false_positive + false_negative
        f1_scores.append(2 * true_positive / denominator if denominator else 0.0)
    return {
        "count": len(actual),
        "accuracy": sum(confusion[i][i] for i in range(len(LABEL_TO_ID))) / total,
        "macro_f1": sum(f1_scores) / len(f1_scores),
        "labels": list(LABEL_TO_ID),
        "confusion_matrix": confusion,
    }


def _make_loader(rows, tokenizer, torch, batch_size, max_length, shuffle):
    from torch.utils.data import DataLoader

    def collate(batch):
        encoded = tokenizer(
            [row["text"] for row in batch],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(
            [LABEL_TO_ID[row["risk"]] for row in batch], dtype=torch.long
        )
        return encoded

    generator = torch.Generator().manual_seed(42) if shuffle else None
    return DataLoader(
        rows,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        generator=generator,
    )


def _evaluate(model, loader, torch, device):
    model.eval()
    actual, predicted = [], []
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            actual.extend(ID_TO_LABEL[index] for index in labels.tolist())
            predicted.extend(
                ID_TO_LABEL[index] for index in logits.argmax(dim=-1).tolist()
            )
    return classification_metrics(actual, predicted)


def train(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    train_rows = read_rows(args.train)
    validation_rows = read_rows(args.validation)
    test_rows = read_rows(args.test)
    validate_splits(train_rows, validation_rows, test_rows)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(LABEL_TO_ID),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_loader = _make_loader(
        train_rows, tokenizer, torch, args.batch_size, args.max_length, True
    )
    validation_loader = _make_loader(
        validation_rows, tokenizer, torch, args.batch_size, args.max_length, False
    )
    test_loader = _make_loader(
        test_rows, tokenizer, torch, args.batch_size, args.max_length, False
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
        validation = _evaluate(model, validation_loader, torch, device)
        print(
            f"epoch={epoch + 1} validation_accuracy={validation['accuracy']:.3f} "
            f"validation_macro_f1={validation['macro_f1']:.3f}"
        )
        if validation["macro_f1"] > best_f1:
            best_f1 = validation["macro_f1"]
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    best_model = AutoModelForSequenceClassification.from_pretrained(output_dir).to(device)
    test_metrics = _evaluate(best_model, test_loader, torch, device)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(test_metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="CSV with doc_id, clause_id, text, risk")
    parser.add_argument("--validation", required=True, help="Document-disjoint validation CSV")
    parser.add_argument("--test", required=True, help="Document-disjoint held-out test CSV")
    parser.add_argument("--output", default="models/legalbert_risk")
    parser.add_argument("--base-model", default="nlpaueb/legal-bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
