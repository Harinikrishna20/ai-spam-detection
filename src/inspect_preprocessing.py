from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset" / "processed"


def main() -> None:
    combined = pd.read_csv(DATA_DIR / "combined_preprocessed.csv")
    print("Preprocessed shape:", combined.shape)
    print("Columns:", list(combined.columns))
    print("\nLabel counts:")
    print(combined["label"].value_counts().to_string())

    print("\nMessage with preprocessing:")
    print(combined[["text", "processed_text", "url_count", "character_count", "word_count"]].head(5).to_string(index=False))

    for split_name in ("train", "validation", "test"):
        split = pd.read_csv(DATA_DIR / f"{split_name}_preprocessed.csv")
        empty_count = int(split["processed_text"].fillna("").str.strip().eq("").sum())
        print(f"{split_name}: {len(split)} records, empty processed_text: {empty_count}")


if __name__ == "__main__":
    main()
