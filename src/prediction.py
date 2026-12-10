from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from scipy import sparse

from src.preprocessing import (
    extract_suspicious_features,
    extract_url_features,
    ensure_nltk_resources,
    preprocess_text,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


class SpamPredictor:
    def __init__(self) -> None:
        selected_path = MODEL_DIR / "selected_model.json"
        if not selected_path.exists():
            raise FileNotFoundError("Train the traditional models before prediction.")
        selection = json.loads(selected_path.read_text(encoding="utf-8"))
        model_name = selection["model"]
        self.model = joblib.load(MODEL_DIR / f"{model_name}.joblib")
        self.vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
        self.feature_columns = json.loads(
            (MODEL_DIR / "feature_columns.json").read_text(encoding="utf-8")
        )
        self.stop_words, self.lemmatizer = ensure_nltk_resources()

    def predict(self, text: str) -> dict:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty.")

        processed = preprocess_text(cleaned, self.stop_words, self.lemmatizer)
        text_features = self.vectorizer.transform([processed])
        url_features = extract_url_features(cleaned)
        suspicious_features = extract_suspicious_features(cleaned)
        numeric_values = [
            url_features["url_count"],
            url_features["has_suspicious_url"],
            len(cleaned),
            len(cleaned.split()),
            suspicious_features["suspicious_word_count"],
            suspicious_features["unusual_character_count"],
        ]
        numeric_features = sparse.csr_matrix([numeric_values], dtype=float)
        combined = sparse.hstack([text_features, numeric_features], format="csr")

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(combined)[0]
            prediction = int(probabilities[1] >= 0.5)
            confidence = float(probabilities[prediction])
        else:
            prediction = int(self.model.predict(combined)[0])
            confidence = 0.5

        return {
            "classification": "Spam" if prediction == 1 else "Legitimate",
            "label": "spam" if prediction == 1 else "legitimate",
            "confidence": round(confidence * 100, 2),
            "processed_text": processed,
            "url_count": url_features["url_count"],
            "has_suspicious_url": bool(url_features["has_suspicious_url"]),
            "suspicious_word_count": suspicious_features["suspicious_word_count"],
            "unusual_character_count": suspicious_features["unusual_character_count"],
        }
