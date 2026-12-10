import unittest

from src.explainability import explain_prediction
from src.preprocessing import extract_suspicious_features


class ExplainabilityTests(unittest.TestCase):
    def test_unusual_character_explanation_names_characters_and_repeats(self) -> None:
        text = "Offer 🎉🎉 — now"
        result = extract_suspicious_features(text)
        result["has_suspicious_url"] = False

        explanations = explain_prediction(text, result)

        self.assertIn(
            "Unusual characters detected: 🎉 (PARTY POPPER, U+1F389) × 2, "
            "— (EM DASH, U+2014).",
            explanations,
        )


if __name__ == "__main__":
    unittest.main()
