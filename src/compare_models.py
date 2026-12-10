from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


def main() -> int:
    validation_path = MODEL_DIR / "model_validation_results.csv"
    if not validation_path.exists():
        raise FileNotFoundError("Run src\\train_model.py before Phase 6.")

    comparison = pd.read_csv(validation_path)
    distilbert_path = MODEL_DIR / "distilbert_test_results.json"
    if distilbert_path.exists():
        distilbert = json.loads(distilbert_path.read_text(encoding="utf-8"))
        comparison = pd.concat(
            [
                comparison,
                pd.DataFrame(
                    [
                        {
                            "model": "distilbert",
                            "accuracy": distilbert["accuracy"],
                            "precision": distilbert["precision"],
                            "recall": distilbert["recall"],
                            "f1": distilbert["f1"],
                            "training_seconds": None,
                            "prediction_seconds_per_sample":
                                distilbert["prediction_seconds_per_sample"],
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    comparison.to_csv(MODEL_DIR / "model_comparison.csv", index=False)
    (MODEL_DIR / "model_comparison.json").write_text(
        comparison.to_json(orient="records", indent=2),
        encoding="utf-8",
    )
    print(comparison.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
