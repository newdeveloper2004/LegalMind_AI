import unittest

from clause_relations import ClauseRelationAnalyzer, select_candidate_pairs


class ClauseRelationTests(unittest.TestCase):
    def test_selects_bounded_unique_similarity_candidates(self):
        pairs = select_candidate_pairs(
            [
                [1.0, 0.91, 0.12, 0.82],
                [0.91, 1.0, 0.2, 0.15],
                [0.12, 0.2, 1.0, 0.74],
                [0.82, 0.15, 0.74, 1.0],
            ],
            candidate_threshold=0.7,
            max_neighbors=1,
        )

        self.assertEqual(pairs, [(0, 1, 0.91), (0, 3, 0.82), (2, 3, 0.74)])

    def test_model_loading_reports_missing_weights(self):
        self.assertIsNone(
            ClauseRelationAnalyzer.load_if_available(
                "missing_sentence_model", "missing_nli_model"
            )
        )


if __name__ == "__main__":
    unittest.main()
