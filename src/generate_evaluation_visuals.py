from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
STATIC_DIR = PROJECT_ROOT / "static" / "images"


def main() -> int:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    comparison_path = MODEL_DIR / "model_comparison.csv"
    if not comparison_path.exists():
        raise FileNotFoundError("Run src\\compare_models.py before generating graphs.")

    comparison = pd.read_csv(comparison_path)
    metrics = ["accuracy", "precision", "recall", "f1"]
    melted = comparison.melt(
        id_vars="model",
        value_vars=metrics,
        var_name="metric",
        value_name="score",
    )

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Spam Detection Model Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(STATIC_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    test_path = MODEL_DIR / "selected_model_test_results.json"
    if test_path.exists():
        import json

        result = json.loads(test_path.read_text(encoding="utf-8"))
        matrix = result["confusion_matrix"]
        cm = [
            [matrix["true_negative"], matrix["false_positive"]],
            [matrix["false_negative"], matrix["true_positive"]],
        ]
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Legitimate", "Spam"],
            yticklabels=["Legitimate", "Spam"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix - {result['model']}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        fig.tight_layout()
        fig.savefig(STATIC_DIR / "confusion_matrix.png", dpi=150)
        plt.close(fig)

    print(f"Saved evaluation visuals under {STATIC_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
