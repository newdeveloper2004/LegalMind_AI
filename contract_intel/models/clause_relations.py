"""Local Sentence-BERT similarity and NLI candidate analysis."""

import os


def select_candidate_pairs(
    similarity_matrix, candidate_threshold=0.55, max_neighbors=5
):
    if max_neighbors <= 0:
        return []
    pair_scores = {}
    for left, row in enumerate(similarity_matrix):
        neighbors = [
            (right, float(score))
            for right, score in enumerate(row)
            if right != left and float(score) >= candidate_threshold
        ]
        neighbors.sort(key=lambda item: item[1], reverse=True)
        for right, score in neighbors[:max_neighbors]:
            pair = tuple(sorted((left, right)))
            pair_scores[pair] = max(score, pair_scores.get(pair, -1.0))
    return [
        (left, right, score)
        for (left, right), score in sorted(
            pair_scores.items(), key=lambda item: item[1], reverse=True
        )
    ]


class ClauseRelationAnalyzer:
    def __init__(
        self,
        embedding_model_dir,
        nli_model_dir,
        candidate_threshold=0.55,
        similarity_threshold=0.78,
        contradiction_threshold=0.7,
        max_neighbors=5,
    ):
        import torch
        import torch.nn.functional as functional
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.functional = functional
        self.embedding_tokenizer = AutoTokenizer.from_pretrained(
            embedding_model_dir, local_files_only=True
        )
        self.embedding_model = AutoModel.from_pretrained(
            embedding_model_dir, local_files_only=True
        )
        self.nli_tokenizer = AutoTokenizer.from_pretrained(
            nli_model_dir, local_files_only=True
        )
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(
            nli_model_dir, local_files_only=True
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.embedding_model.to(self.device).eval()
        self.nli_model.to(self.device).eval()
        labels = {
            int(index): str(label).lower().replace("-", "_")
            for index, label in self.nli_model.config.id2label.items()
        }
        contradictions = [
            index for index, label in labels.items() if "contradict" in label
        ]
        if len(contradictions) != 1:
            raise ValueError(
                "The NLI model must define exactly one contradiction label."
            )
        self.contradiction_index = contradictions[0]
        self.candidate_threshold = candidate_threshold
        self.similarity_threshold = similarity_threshold
        self.contradiction_threshold = contradiction_threshold
        self.max_neighbors = max_neighbors

    @classmethod
    def load_if_available(cls, embedding_model_dir, nli_model_dir):
        if not all(
            os.path.isfile(os.path.join(path, "config.json"))
            for path in (embedding_model_dir, nli_model_dir)
        ):
            return None
        return cls(embedding_model_dir, nli_model_dir)

    def _embed(self, texts):
        batches = []
        for start in range(0, len(texts), 16):
            encoded = self.embedding_tokenizer(
                texts[start : start + 16],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self.torch.inference_mode():
                hidden = self.embedding_model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                batches.append(self.functional.normalize(pooled, p=2, dim=1))
        return self.torch.cat(batches, dim=0)

    def _contradiction_probabilities(self, pairs):
        probabilities = []
        ordered_texts = []
        for left_text, right_text, _ in pairs:
            ordered_texts.extend(
                ((left_text, right_text), (right_text, left_text))
            )
        for start in range(0, len(ordered_texts), 16):
            batch = ordered_texts[start : start + 16]
            encoded = self.nli_tokenizer(
                [pair[0] for pair in batch],
                [pair[1] for pair in batch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self.torch.inference_mode():
                logits = self.nli_model(**encoded).logits
                batch_probabilities = self.torch.softmax(logits, dim=-1)[
                    :, self.contradiction_index
                ]
            probabilities.extend(batch_probabilities.cpu().tolist())
        return [
            (probabilities[index] + probabilities[index + 1]) / 2
            for index in range(0, len(probabilities), 2)
        ]

    def analyze(self, clauses):
        usable = [
            clause
            for clause in clauses
            if isinstance(clause.get("text"), str) and clause["text"].strip()
        ]
        if len(usable) < 2:
            return []

        embeddings = self._embed([clause["text"] for clause in usable])
        similarities = embeddings @ embeddings.T
        candidate_pairs = select_candidate_pairs(
            similarities.cpu().tolist(),
            self.candidate_threshold,
            self.max_neighbors,
        )
        pairs = [
            (
                usable[left]["text"],
                usable[right]["text"],
                similarity,
                left,
                right,
            )
            for left, right, similarity in candidate_pairs
        ]
        probabilities = self._contradiction_probabilities(
            [
                (left_text, right_text, similarity)
                for left_text, right_text, similarity, _, _ in pairs
            ]
        )
        relations = []
        for pair, contradiction_probability in zip(pairs, probabilities):
            _, _, similarity, left, right = pair
            contradictory = contradiction_probability >= self.contradiction_threshold
            if not contradictory and similarity < self.similarity_threshold:
                continue
            relations.append(
                {
                    "clause_id_a": usable[left]["clause_id"],
                    "clause_id_b": usable[right]["clause_id"],
                    "heading_a": usable[left].get("heading", ""),
                    "heading_b": usable[right].get("heading", ""),
                    "similarity": round(similarity, 4),
                    "contradiction_probability": round(
                        contradiction_probability, 4
                    ),
                    "relation": (
                        "potential_contradiction" if contradictory else "similar"
                    ),
                    "needs_review": True,
                }
            )
        return relations
