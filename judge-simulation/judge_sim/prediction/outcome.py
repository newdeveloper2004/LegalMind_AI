"""Case outcome prediction (FE-5): likely verdict from the facts and the retrieved precedents.

Two signals are blended:
  1. A text classifier (TF-IDF + logistic regression) trained on the corpus. To avoid learning
     the operative order itself, it sees only the *opening* of each judgment (facts and
     arguments), never the court's analysis or final order.
  2. A precedent vote: the outcomes of the retrieved precedents, weighted by retrieval score.

Labels are from the claimant's side (appellant / petitioner / plaintiff):
allowed, dismissed, partly_allowed, remanded.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..schemas import Judgment, Outcome, OutcomePrediction, Precedent

log = logging.getLogger(__name__)

LABELS = [Outcome.ALLOWED, Outcome.DISMISSED, Outcome.PARTLY_ALLOWED, Outcome.REMANDED]
LABEL_NAMES = [l.value for l in LABELS]


def facts_view(j: Judgment, max_words: int = 600) -> str:
    """Opening of the judgment: header, facts and arguments, without the analysis or order."""
    words = j.text.split()
    cut = min(max_words, max(80, int(len(words) * 0.35)))
    head = " ".join(words[:cut])
    return f"{j.case_type} {j.legal_area} {head}"


class OutcomePredictor:
    def __init__(self, model_weight: float = 0.5):
        self.pipeline = None
        self.model_weight = model_weight
        self.metrics: dict = {}

    # ------------------------------------------------------------------ training
    def fit(self, judgments: list[Judgment], test_size: float = 0.2, seed: int = 42) -> dict:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, classification_report, f1_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline

        data = [(facts_view(j), j.outcome.value) for j in judgments if j.outcome in LABELS]
        X, y = [d[0] for d in data], [d[1] for d in data]
        if len(set(y)) < 2:
            raise ValueError("need at least two outcome classes to train")
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)

        def make():
            return make_pipeline(
                TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=150_000,
                                stop_words="english"),
                LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0),
            )

        self.pipeline = make().fit(Xtr, ytr)
        pred = self.pipeline.predict(Xte)
        majority = max(set(ytr), key=ytr.count)
        self.metrics = {
            "n_train": len(Xtr), "n_test": len(Xte),
            "accuracy": round(float(accuracy_score(yte, pred)), 4),
            "macro_f1": round(float(f1_score(yte, pred, average="macro")), 4),
            "majority_baseline_accuracy": round(sum(1 for t in yte if t == majority) / len(yte), 4),
            "report": classification_report(yte, pred, zero_division=0),
        }
        # refit on everything for deployment
        self.pipeline = make().fit(X, y)
        return self.metrics

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "metrics": self.metrics, "model_weight": self.model_weight}, path)

    @classmethod
    def load(cls, path: str | Path) -> "OutcomePredictor":
        import joblib

        d = joblib.load(path)
        obj = cls(d.get("model_weight", 0.5))
        obj.pipeline, obj.metrics = d["pipeline"], d.get("metrics", {})
        return obj

    # ------------------------------------------------------------------ inference
    @staticmethod
    def precedent_vote(precedents: list[Precedent]) -> np.ndarray | None:
        votes = np.zeros(len(LABELS))
        for p in precedents:
            if p.outcome in LABELS:
                votes[LABELS.index(p.outcome)] += max(p.score, 1e-3)
        if votes.sum() == 0:
            return None
        # Laplace smoothing so one precedent cannot produce 100% certainty
        votes = votes + 0.25
        return votes / votes.sum()

    def predict(self, facts: str, precedents: list[Precedent], legal_area: str = "") -> OutcomePrediction:
        vote = self.precedent_vote(precedents)
        model_p = None
        if self.pipeline is not None:
            classes = list(self.pipeline.classes_)
            raw = self.pipeline.predict_proba([f"{legal_area} {facts}"])[0]
            model_p = np.array([raw[classes.index(n)] if n in classes else 0.0 for n in LABEL_NAMES])

        if model_p is not None and vote is not None:
            probs, method = self.model_weight * model_p + (1 - self.model_weight) * vote, "classifier+precedent-vote"
        elif model_p is not None:
            probs, method = model_p, "classifier"
        elif vote is not None:
            probs, method = vote, "precedent-vote"
        else:
            return OutcomePrediction(label=Outcome.UNKNOWN, confidence=0.0, probabilities={},
                                     method="none", explanation="No trained model and no labelled precedents.")

        i = int(np.argmax(probs))
        agree = [p.case_name for p in precedents if p.outcome == LABELS[i]]
        expl = (f"{len(agree)} of {len(precedents)} retrieved precedents ended '{LABEL_NAMES[i].replace('_', ' ')}'."
                if precedents else "")
        return OutcomePrediction(
            label=LABELS[i], confidence=round(float(probs[i]), 3),
            probabilities={n: round(float(p), 3) for n, p in zip(LABEL_NAMES, probs)},
            method=method, explanation=expl,
        )
