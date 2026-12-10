from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset" / "processed"


def main() -> None:
    combined = pd.read_csv(DATA_DIR / "combined_clean.csv")
    balanced = pd.read_csv(DATA_DIR / "combined_balanced.csv")
    print("Combined dataset shape:", combined.shape)
    print("\nColumns:", list(combined.columns))
    print("\nLabels:")
    print(combined["label"].value_counts().to_string())
    print("\nBalanced labels:")
    print(balanced["label"].value_counts().to_string())
    print("\nSource and type counts:")
    print(pd.crosstab(combined["source"], combined["message_type"]).to_string())
    print("\nFirst five records:")
    print(combined[["text", "label", "message_type", "source"]].head().to_string(index=False))

    print("\nSplit verification:")
    for name in ("train", "validation", "test"):
        split = pd.read_csv(DATA_DIR / f"{name}.csv")
        print(f"{name}: {len(split)} records")
        print(split["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
