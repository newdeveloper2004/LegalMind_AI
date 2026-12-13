"""Optional LegalBERT risk-severity classifier trained on labelled contract clauses."""

import os


LABELS = {"critical": "Critical", "warning": "Warning", "safe": "Safe"}


class RiskClassifier:
    def __init__(self, model_dir=None, threshold=0.5):
        self.threshold = threshold
        self.model = None
        if not model_dir or not os.path.isfile(os.path.join(model_dir, "config.json")):
            print("[risk_classifier] model folder not found -> risk signal unavailable")
            return

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.id2label = {
            int(index): LABELS.get(str(label).strip().lower())
            for index, label in self.model.config.id2label.items()
        }
        if set(self.id2label.values()) != set(LABELS.values()):
            raise ValueError(
                "Risk model labels must be Critical, Warning and Safe."
            )
        print(f"[risk_classifier] loaded {model_dir}")

    def predict(self, clauses, batch=16):
        if self.model is None:
            return [
                {
                    "risk": None,
                    "prediction": None,
                    "confidence": 0.0,
                    "status": "unavailable",
                }
                for _ in clauses
            ]

        output = []
        for start in range(0, len(clauses), batch):
            batch_clauses = clauses[start : start + batch]
            encoded = self.tokenizer(
                [clause["text"] for clause in batch_clauses],
                truncation=True,
                max_length=256,
                padding=True,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self.torch.inference_mode():
                probabilities = self.torch.softmax(self.model(**encoded).logits, dim=-1)
            confidences, indices = probabilities.max(dim=-1)
            for confidence, index in zip(confidences.tolist(), indices.tolist()):
                prediction = self.id2label[index]
                accepted = confidence >= self.threshold
                output.append(
                    {
                        "risk": prediction if accepted else None,
                        "prediction": prediction,
                        "confidence": round(confidence, 3),
                        "status": "ready" if accepted else "low_confidence",
                    }
                )
        return output
