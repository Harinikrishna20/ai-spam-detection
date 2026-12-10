from pathlib import Path

import joblib
from scipy import sparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


def main() -> None:
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    print("TF-IDF vocabulary size:", len(vectorizer.vocabulary_))
    print("Vocabulary sample:", sorted(vectorizer.vocabulary_)[:20])

    for name in ("train", "validation", "test"):
        features = sparse.load_npz(MODEL_DIR / f"{name}_features.npz")
        labels_path = MODEL_DIR / f"{name}_labels.csv"
        with labels_path.open("r", encoding="utf-8") as file:
            spam_count = sum(int(line.strip()) for line in file.readlines()[1:])
        print(
            f"{name}: shape={features.shape}, nonzero={features.nnz}, "
            f"spam_count={spam_count}"
        )


if __name__ == "__main__":
    main()
