from __future__ import annotations

import json

from src.database import get_connection


def retrain_approved_feedback() -> dict[str, int | str]:
    with get_connection() as connection:
        approved_count = connection.execute(
            "SELECT COUNT(*) FROM feedback WHERE status = 'approved'"
        ).fetchone()[0]
    if approved_count == 0:
        raise ValueError("There are no approved feedback examples to train on.")

    from src import compare_models, feature_extraction, preprocessing
    from src.train_model import train_and_save

    preprocessing.main()
    feature_extraction.main()
    train_and_save()
    compare_models.main()

    from src.prediction import MODEL_DIR

    selection = json.loads(
        (MODEL_DIR / "selected_model.json").read_text(encoding="utf-8")
    )
    return {
        "approved_examples": int(approved_count),
        "model": str(selection["model"]),
    }
