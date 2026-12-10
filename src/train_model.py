from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
RANDOM_SEED = 42


def load_features(name: str) -> tuple[sparse.csr_matrix, pd.Series]:
    features = sparse.load_npz(MODEL_DIR / f"{name}_features.npz")
    labels = pd.read_csv(MODEL_DIR / f"{name}_labels.csv").iloc[:, 0]
    return features, labels


def build_models() -> dict[str, object]:
    return {
        "naive_bayes": MultinomialNB(alpha=0.5),
        "logistic_regression": LogisticRegression(
            C=2.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_SEED,
            solver="liblinear",
        ),
        "linear_svm": LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=5000,
            random_state=RANDOM_SEED,
            dual="auto",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        "xgboost": XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_SEED,
            base_score=0.5,
        ),
    }


def train_and_save() -> pd.DataFrame:
    train_features, train_labels = load_features("train")
    validation_features, validation_labels = load_features("validation")
    models = build_models()
    rows = []

    for name, model in models.items():
        started = time.perf_counter()
        model.fit(train_features, train_labels)
        training_seconds = time.perf_counter() - started

        prediction_started = time.perf_counter()
        predictions = model.predict(validation_features)
        prediction_seconds = (
            time.perf_counter() - prediction_started
        ) / max(len(validation_labels), 1)

        joblib.dump(model, MODEL_DIR / f"{name}.joblib")

        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
        )

        rows.append(
            {
                "model": name,
                "accuracy": float(accuracy_score(validation_labels, predictions)),
                "precision": float(
                    precision_score(validation_labels, predictions, zero_division=0)
                ),
                "recall": float(
                    recall_score(validation_labels, predictions, zero_division=0)
                ),
                "f1": float(f1_score(validation_labels, predictions, zero_division=0)),
                "training_seconds": training_seconds,
                "prediction_seconds_per_sample": prediction_seconds,
            }
        )
        print(
            f"{name}: validation F1={rows[-1]['f1']:.4f}, "
            f"accuracy={rows[-1]['accuracy']:.4f}"
        )

    results = pd.DataFrame(rows).sort_values(
        ["f1", "accuracy"],
        ascending=False,
    )
    results.to_csv(MODEL_DIR / "model_validation_results.csv", index=False)
    (MODEL_DIR / "model_validation_results.json").write_text(
        results.to_json(orient="records", indent=2),
        encoding="utf-8",
    )
    (MODEL_DIR / "model_state.json").write_text(
        json.dumps(
            {
                "test_metrics_stale": True,
                "trained_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    selected = str(results.iloc[0]["model"])
    (MODEL_DIR / "selected_model.json").write_text(
        json.dumps(
            {
                "model": selected,
                "selection_metric": "validation_f1",
                "test_used": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Selected model by validation F1: {selected}")
    return results


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_and_save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
