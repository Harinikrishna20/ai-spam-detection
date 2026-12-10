import unittest

from src.prediction import SpamPredictor


class TiedProbabilityModel:
    def predict(self, features):
        return [0]

    def predict_proba(self, features):
        return [[0.5, 0.5]]


class PredictionTests(unittest.TestCase):
    def test_exact_probability_tie_is_classified_as_spam(self) -> None:
        predictor = SpamPredictor()
        predictor.model = TiedProbabilityModel()

        result = predictor.predict("A neutral message")

        self.assertEqual(result["label"], "spam")
        self.assertEqual(result["confidence"], 50.0)


if __name__ == "__main__":
    unittest.main()
