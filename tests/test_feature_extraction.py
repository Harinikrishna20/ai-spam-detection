import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.feature_extraction import (
    build_features,
    fit_vectorizer,
    merge_approved_feedback,
)


class FeatureExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.train = pd.DataFrame(
            {
                "processed_text": [
                    "win free prize",
                    "meeting tomorrow",
                    "claim cash reward",
                    "hello friend",
                ],
                "label": ["spam", "legitimate", "spam", "legitimate"],
                "url_count": [1, 0, 1, 0],
                "has_suspicious_url": [1, 0, 0, 0],
                "character_count": [30, 20, 25, 12],
                "word_count": [3, 2, 3, 2],
                "suspicious_word_count": [3, 0, 3, 0],
                "unusual_character_count": [1, 0, 0, 0],
            }
        )
        self.vectorizer = fit_vectorizer(
            self.train["processed_text"],
            min_df=1,
            max_df=1.0,
        )

    def test_vectorizer_is_fitted_on_training_text_only(self) -> None:
        vocabulary = set(self.vectorizer.vocabulary_)
        self.assertNotIn("validation_only_word", vocabulary)

    def test_features_include_text_and_numeric_columns(self) -> None:
        features, labels = build_features(self.train, self.vectorizer)
        self.assertEqual(features.shape[0], len(self.train))
        self.assertGreater(features.shape[1], len(self.vectorizer.vocabulary_))
        self.assertEqual(labels.tolist(), [1, 0, 1, 0])

    def test_unknown_validation_text_is_still_transformable(self) -> None:
        validation = pd.DataFrame(
            {
                "processed_text": ["unknown message"],
                "label": ["legitimate"],
                "url_count": [0],
                "has_suspicious_url": [0],
                "character_count": [15],
                "word_count": [2],
                "suspicious_word_count": [0],
                "unusual_character_count": [0],
            }
        )
        features, labels = build_features(validation, self.vectorizer)
        self.assertEqual(features.shape[0], 1)
        self.assertEqual(labels.tolist(), [0])

    def test_approved_feedback_replaces_conflicting_training_label(self) -> None:
        train = pd.DataFrame(
            {
                "text": ["same message", "keep this"],
                "label": ["spam", "legitimate"],
            }
        )
        feedback = pd.DataFrame(
            {
                "text": ["same message", "new message"],
                "label": ["legitimate", "spam"],
            }
        )

        merged = merge_approved_feedback(train, feedback)

        self.assertEqual(len(merged), 3)
        corrected = merged[merged["text"] == "same message"]
        self.assertEqual(corrected["label"].tolist(), ["legitimate"])
        self.assertIn("processed_text", merged.columns)

    def test_conflicting_approved_feedback_is_rejected(self) -> None:
        feedback = pd.DataFrame(
            {
                "text": ["same message", "same message"],
                "label": ["spam", "legitimate"],
            }
        )

        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            merge_approved_feedback(self.train, feedback)


if __name__ == "__main__":
    unittest.main()
