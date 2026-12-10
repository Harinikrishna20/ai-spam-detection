from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    get_linear_schedule_with_warmup,
)

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
DISTILBERT_DIR = MODEL_DIR / "distilbert"
RANDOM_SEED = 42


def load_split(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Complete Phases 1 through 3 first."
        )
    return pd.read_csv(path)


def prepare_dataset(
    texts: pd.Series,
    labels: pd.Series,
    tokenizer: DistilBertTokenizerFast,
    batch_size: int,
):
    encoded = tokenizer(
        texts.fillna("").astype(str).tolist(),
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt",
    )
    label_tensor = torch.tensor(
        labels.map({"legitimate": 0, "spam": 1}).astype(int).tolist(),
        dtype=torch.long,
    )
    dataset = torch.utils.data.TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        label_tensor,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
    )


def evaluate(
    model: DistilBertForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits
            predicted = logits.argmax(dim=-1).cpu().tolist()
            predictions.extend(predicted)
            targets.extend(labels.tolist())

    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
    }


def main() -> int:
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Training device: {device}")

    train_df = load_split("train")
    validation_df = load_split("validation")
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
    )
    model.to(device)

    batch_size = 8
    epochs = 1
    train_loader = prepare_dataset(
        train_df["text"],
        train_df["label"],
        tokenizer,
        batch_size,
    )
    validation_loader = prepare_dataset(
        validation_df["text"],
        validation_df["label"],
        tokenizer,
        batch_size,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )
    best_f1 = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        batch_iterator = tqdm(train_loader, desc=f"Epoch {epoch}") if tqdm else train_loader
        for batch_number, (input_ids, attention_mask, labels) in enumerate(batch_iterator, start=1):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            result = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            result.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(result.loss.item())
            if tqdm is None and batch_number % 25 == 0:
                print(f"Epoch {epoch}: batch {batch_number}/{len(train_loader)}")

        metrics = evaluate(model, validation_loader, device)
        print(
            f"Epoch {epoch}: loss={running_loss / max(len(train_loader), 1):.4f}, "
            f"validation F1={metrics['f1']:.4f}"
        )
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            DISTILBERT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(DISTILBERT_DIR)
            tokenizer.save_pretrained(DISTILBERT_DIR)

    (MODEL_DIR / "distilbert_validation_results.json").write_text(
        json.dumps(
            {
                "model": "distilbert",
                "validation_f1": best_f1,
                "device": str(device),
                "epochs": epochs,
                "batch_size": batch_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved best DistilBERT validation model under {DISTILBERT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
