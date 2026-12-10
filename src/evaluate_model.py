from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


def main() -> int:
    selected_path = MODEL_DIR / "selected_model.json"
    if not selected_path.exists():
        raise FileNotFoundError("Run src\\train_model.py before Phase 4 evaluation.")

    selection = json.loads(selected_path.read_text(encoding="utf-8"))
    selected_name = selection["model"]
    model = joblib.load(MODEL_DIR / f"{selected_name}.joblib")
    test_features = sparse.load_npz(MODEL_DIR / "test_features.npz")
    test_labels = pd.read_csv(MODEL_DIR / "test_labels.csv").iloc[:, 0]

    started = time.perf_counter()
    predictions = model.predict(test_features)
    prediction_seconds = time.perf_counter() - started
    matrix = confusion_matrix(test_labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = int(matrix[0, 0]), int(matrix[0, 1]), int(matrix[1, 0]), int(matrix[1, 1])

    result = {
        "model": selected_name,
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "precision": float(precision_score(test_labels, predictions, zero_division=0)),
        "recall": float(recall_score(test_labels, predictions, zero_division=0)),
        "f1": float(f1_score(test_labels, predictions, zero_division=0)),
        "false_positive_rate": fp / max(tn + fp, 1),
        "false_negative_rate": fn / max(tp + fn, 1),
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        },
        "prediction_seconds": prediction_seconds,
        "prediction_seconds_per_sample": prediction_seconds / max(len(test_labels), 1),
    }

    pd.DataFrame([result]).to_csv(MODEL_DIR / "selected_model_test_results.csv", index=False)
    (MODEL_DIR / "selected_model_test_results.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    state_path = MODEL_DIR / "model_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    state["test_metrics_stale"] = False
    state["last_test_evaluation"] = datetime.now(timezone.utc).isoformat()
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
