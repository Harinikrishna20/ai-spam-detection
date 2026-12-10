from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src.database import get_connection, initialize_database
from src.preprocessing import preprocess_dataframe


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
FEATURE_COLUMNS = [
    "url_count",
    "has_suspicious_url",
    "character_count",
    "word_count",
    "suspicious_word_count",
    "unusual_character_count",
]


def load_split(split_name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{split_name}_preprocessed.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Complete Phase 1 and Phase 2 before Phase 3."
        )
    return pd.read_csv(path)


def merge_approved_feedback(
    train_df: pd.DataFrame,
    feedback_df: pd.DataFrame,
) -> pd.DataFrame:
    if feedback_df.empty:
        return train_df

    feedback = feedback_df[["text", "label"]].copy()
    feedback["text"] = feedback["text"].fillna("").astype(str)
    feedback["label"] = feedback["label"].astype(str).str.lower()
    if not feedback["label"].isin({"spam", "legitimate"}).all():
        raise ValueError("Approved feedback has an invalid corrected label.")

    feedback["_normalized_text"] = feedback["text"].map(
        lambda value: re.sub(r"\s+", " ", value).strip().casefold()
    )
    conflicting_labels = feedback.groupby("_normalized_text")["label"].nunique()
    if (conflicting_labels > 1).any():
        raise ValueError("Approved feedback contains conflicting labels for a message.")
    feedback = feedback.drop_duplicates("_normalized_text", keep="last")

    train = train_df.copy()
    train["_normalized_text"] = train["text"].fillna("").astype(str).map(
        lambda value: re.sub(r"\s+", " ", value).strip().casefold()
    )
    feedback_messages = set(feedback["_normalized_text"])
    train = train[~train["_normalized_text"].isin(feedback_messages)]
    train = train.drop(columns="_normalized_text")

    feedback = feedback.drop(columns="_normalized_text")
    processed_feedback = preprocess_dataframe(feedback)
    return pd.concat([train, processed_feedback], ignore_index=True, sort=False)


def load_approved_feedback() -> pd.DataFrame:
    initialize_database()
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT original_message AS text, corrected_label AS label
            FROM feedback
            WHERE status = 'approved'
            ORDER BY id
            """
        ).fetchall()
    return pd.DataFrame([dict(row) for row in rows], columns=["text", "label"])


def fit_vectorizer(
    train_text: pd.Series,
    min_df: int = 2,
    max_df: float = 0.98,
) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
        strip_accents="unicode",
        max_features=50000,
    )
    vectorizer.fit(train_text.fillna("").astype(str))
    return vectorizer


def build_features(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
) -> tuple[sparse.csr_matrix, pd.Series]:
    text_features = vectorizer.transform(df["processed_text"].fillna("").astype(str))
    numeric = df[FEATURE_COLUMNS].fillna(0).astype(float)
    numeric_features = sparse.csr_matrix(numeric.values)
    combined = sparse.hstack([text_features, numeric_features], format="csr")
    labels = df["label"].map({"legitimate": 0, "spam": 1})
    if labels.isna().any():
        raise ValueError("Unexpected label found. Labels must be legitimate or spam.")
    return combined, labels.astype(int)


def save_dataset(
    name: str,
    features: sparse.csr_matrix,
    labels: pd.Series,
) -> None:
    sparse.save_npz(MODEL_DIR / f"{name}_features.npz", features)
    labels.to_csv(MODEL_DIR / f"{name}_labels.csv", index=False)


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        name: load_split(name)
        for name in ("train", "validation", "test")
    }
    splits["train"] = merge_approved_feedback(
        splits["train"],
        load_approved_feedback(),
    )

    vectorizer = fit_vectorizer(splits["train"]["processed_text"])

    for name, split in splits.items():
        features, labels = build_features(split, vectorizer)
        save_dataset(name, features, labels)
        print(
            f"{name}: shape={features.shape}, nonzero={features.nnz}, "
            f"spam={int(labels.sum())}"
        )

    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
    (MODEL_DIR / "feature_columns.json").write_text(
        json.dumps(FEATURE_COLUMNS, indent=2),
        encoding="utf-8",
    )
    (MODEL_DIR / "feature_extraction_config.json").write_text(
        json.dumps(
            {
                "ngram_range": [1, 2],
                "min_df": 2,
                "max_df": 0.98,
                "sublinear_tf": True,
                "max_features": 50000,
                "text_feature_count": len(vectorizer.get_feature_names_out()),
                "numeric_feature_columns": FEATURE_COLUMNS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved vectorizer: {MODEL_DIR / 'tfidf_vectorizer.joblib'}")
    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
