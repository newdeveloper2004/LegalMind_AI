"""XGBoost risk scoring and SHAP explanations for contract clauses."""

import os


LABEL_TO_ID = {"Critical": 0, "Warning": 1, "Safe": 2}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
KEYWORD_GROUPS = {
    "liability": ("liable", "liability", "indemn"),
    "termination": ("terminat", "notice", "re-enter"),
    "penalty": ("penalty", "forfeit", "liquidated damages"),
    "restraint": ("non-compete", "non compete", "exclusive", "restraint"),
    "dispute": ("arbitration", "arbitrator", "court", "proceedings"),
    "renewal": ("renew", "auto-renew"),
    "foreign_law": ("england", "london", "foreign law"),
    "unilateral_change": ("amend at will", "unilaterally", "revise or withdraw"),
}


def extract_features(clause, missing_clause_count=0):
    clause_type = clause.get("clause_type") or clause.get("type") or {}
    if isinstance(clause_type, dict):
        type_name = clause_type.get("type", "Other")
        type_source = clause_type.get("source", "unknown")
        type_confidence = float(clause_type.get("confidence", 0.0) or 0.0)
    else:
        type_name = str(clause_type)
        type_source = "unknown"
        type_confidence = 0.0

    text = str(clause.get("text", ""))
    normalized_text = text.lower()
    fired_rules = clause.get("rules_fired") or []
    risk_model = clause.get("risk_model") or {}
    rule_names = [
        str(rule.get("rule", "unknown"))
        for rule in fired_rules
        if isinstance(rule, dict)
    ]
    retrieved_count = len(
        clause.get("citation_details") or []
    ) + len(clause.get("rule_citations") or clause.get("retrieved") or [])
    features = {
        "clause_type": str(type_name),
        "clause_type_source": str(type_source),
        "rules_risk": str(clause.get("rules_risk", "Safe")),
        "bert_risk": str(
            clause.get("bert_risk") or risk_model.get("risk") or "unavailable"
        ),
        "risk_model_status": str(risk_model.get("status", "unavailable")),
        "risk_model_confidence": float(risk_model.get("confidence", 0.0) or 0.0),
        "clause_type_confidence": type_confidence,
        "rule_count": len(rule_names),
        "word_count": len(text.split()),
        "character_count": len(text),
        "retrieved_statute_count": retrieved_count,
        "missing_standard_clause_count": int(missing_clause_count),
    }
    for rule_name in rule_names:
        features[f"rule_{rule_name}"] = 1
    for group, terms in KEYWORD_GROUPS.items():
        features[f"keyword_{group}"] = int(
            any(term in normalized_text for term in terms)
        )
    return features


def expected_risk_score(probabilities, missing_clause_count=0):
    if probabilities:
        base_score = 100 * sum(
            row[0] + 0.4 * row[1] for row in probabilities
        ) / len(probabilities)
    else:
        base_score = 0
    missing_penalty = min(20, 5 * max(0, int(missing_clause_count)))
    return min(100, round(base_score) + missing_penalty)


class XGBRiskScorer:
    def __init__(self, model, vectorizer):
        self.model = model
        self.vectorizer = vectorizer
        self.explainer = None

    @classmethod
    def load_if_available(cls, model_dir):
        model_path = os.path.join(model_dir, "model.json")
        vectorizer_path = os.path.join(model_dir, "vectorizer.joblib")
        if not (os.path.isfile(model_path) and os.path.isfile(vectorizer_path)):
            return None

        import joblib
        from xgboost import XGBClassifier

        model = XGBClassifier()
        model.load_model(model_path)
        vectorizer = joblib.load(vectorizer_path)
        return cls(model, vectorizer)

    def _explain(self, matrix):
        import numpy as np
        import shap

        if self.explainer is None:
            self.explainer = shap.TreeExplainer(self.model)
        values = self.explainer.shap_values(matrix)
        if hasattr(values, "values"):
            values = values.values

        feature_names = self.vectorizer.get_feature_names_out()
        if isinstance(values, list):
            per_class = [np.asarray(value) for value in values]
        else:
            values = np.asarray(values)
            if values.ndim == 3 and values.shape[1] == len(feature_names):
                per_class = [values[:, :, index] for index in range(values.shape[2])]
            elif values.ndim == 3 and values.shape[2] == len(feature_names):
                per_class = [values[:, index, :] for index in range(values.shape[1])]
            elif values.ndim == 2:
                per_class = [values]
            else:
                raise ValueError(f"Unexpected SHAP output shape: {values.shape}")

        def top_factors(sample_index, class_index):
            if class_index >= len(per_class):
                return []
            row = per_class[class_index][sample_index]
            indices = sorted(
                range(len(row)), key=lambda index: abs(float(row[index])), reverse=True
            )[:5]
            return [
                {
                    "feature": str(feature_names[index]),
                    "impact": round(float(row[index]), 4),
                }
                for index in indices
                if float(row[index]) != 0
            ]

        return [
            {
                "critical_factors": top_factors(index, LABEL_TO_ID["Critical"]),
                "warning_factors": top_factors(index, LABEL_TO_ID["Warning"]),
            }
            for index in range(len(per_class[0]))
        ]

    def score_report(self, report):
        clauses = report.get("clauses", [])
        missing_count = len(report.get("summary", {}).get("missing_clauses", []))
        features = [
            extract_features(clause, missing_count) for clause in clauses
        ]
        if not features:
            return {"risk_score": expected_risk_score([], missing_count), "clauses": {}}

        matrix = self.vectorizer.transform(features)
        probabilities = self.model.predict_proba(matrix)
        class_indices = {int(label): index for index, label in enumerate(self.model.classes_)}
        if set(class_indices) != set(ID_TO_LABEL):
            raise ValueError("The XGBoost model must contain all three risk classes.")

        normalized_probabilities = [
            [
                float(row[class_indices[LABEL_TO_ID["Critical"]]]),
                float(row[class_indices[LABEL_TO_ID["Warning"]]]),
                float(row[class_indices[LABEL_TO_ID["Safe"]]]),
            ]
            for row in probabilities
        ]
        explanations = self._explain(matrix)
        clause_results = {}
        for index, clause in enumerate(clauses):
            row = normalized_probabilities[index]
            clause_results[clause["clause_id"]] = {
                "probabilities": {
                    label: round(row[LABEL_TO_ID[label]], 4)
                    for label in LABEL_TO_ID
                },
                "explanation_scale": "raw_class_margin",
                **explanations[index],
            }
        return {
            "risk_score": expected_risk_score(normalized_probabilities, missing_count),
            "clauses": clause_results,
        }
