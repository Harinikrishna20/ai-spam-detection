from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
DISTILBERT_DIR = MODEL_DIR / "distilbert"


def main() -> int:
    if not DISTILBERT_DIR.exists():
        raise FileNotFoundError("Run src\\train_distilbert.py before this evaluation.")

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    tokenizer = DistilBertTokenizerFast.from_pretrained(DISTILBERT_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(DISTILBERT_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    encoded = tokenizer(
        test_df["text"].fillna("").astype(str).tolist(),
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt",
    )
    labels = torch.tensor(
        test_df["label"].map({"legitimate": 0, "spam": 1}).astype(int).tolist(),
        dtype=torch.long,
    )
    loader = DataLoader(
        torch.utils.data.TensorDataset(
            encoded["input_ids"],
            encoded["attention_mask"],
            labels,
        ),
        batch_size=8,
    )

    predictions = []
    targets = []
    started = time.perf_counter()
    with torch.no_grad():
        for input_ids, attention_mask, batch_labels in loader:
            logits = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
            ).logits
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
            targets.extend(batch_labels.tolist())
    prediction_seconds = time.perf_counter() - started

    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    tn, fp, fn, tp = int(matrix[0, 0]), int(matrix[0, 1]), int(matrix[1, 0]), int(matrix[1, 1])
    result = {
        "model": "distilbert",
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "false_positive_rate": fp / max(tn + fp, 1),
        "false_negative_rate": fn / max(tp + fn, 1),
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        },
        "prediction_seconds": prediction_seconds,
        "prediction_seconds_per_sample": prediction_seconds / max(len(targets), 1),
    }
    (MODEL_DIR / "distilbert_test_results.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame([result]).to_csv(
        MODEL_DIR / "distilbert_test_results.csv",
        index=False,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
