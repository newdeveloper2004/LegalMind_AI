import unittest

from risk_classifier import RiskClassifier


class RiskClassifierFallbackTests(unittest.TestCase):
    def test_unavailable_model_is_explicit(self):
        classifier = RiskClassifier()

        result = classifier.predict([{"text": "The agreement term is one year."}])

        self.assertEqual(
            result,
            [
                {
                    "risk": None,
                    "prediction": None,
                    "confidence": 0.0,
                    "status": "unavailable",
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
