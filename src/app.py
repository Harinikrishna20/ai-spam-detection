from __future__ import annotations

import sys
from pathlib import Path
import json
import threading

from flask import Flask, jsonify, render_template, request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database import get_connection, initialize_database
from src.explainability import explain_prediction
from src.feedback_training import retrain_approved_feedback
from src.prediction import SpamPredictor


app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "templates"),
    static_folder=str(PROJECT_ROOT / "static"),
)
initialize_database()
predictor = SpamPredictor()
model_retraining_lock = threading.Lock()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/detect")
def detect_page():
    return render_template("detect.html")


@app.get("/dashboard")
def dashboard_page():
    return render_template("dashboard.html")


@app.get("/comparison")
def comparison_page():
    return render_template("comparison.html")


@app.get("/feedback")
def feedback_page():
    return render_template("feedback.html")


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    message_type = str(payload.get("message_type", "sms")).lower()
    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400
    if len(message) > 10000:
        return jsonify({"error": "Message exceeds 10,000 characters."}), 400
    if message_type not in {"sms", "email"}:
        return jsonify({"error": "Message type must be sms or email."}), 400

    try:
        result = predictor.predict(message)
        explanations = explain_prediction(message, result)
        with get_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions (
                    message, message_type, predicted_label, confidence,
                    suspicious_word_count, url_count, unusual_character_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message,
                    message_type,
                    result["label"],
                    result["confidence"],
                    result["suspicious_word_count"],
                    result["url_count"],
                    result["unusual_character_count"],
                ),
            )
            prediction_id = cursor.lastrowid
        result["prediction_id"] = prediction_id
        result["explanations"] = explanations
        return jsonify(result)
    except Exception as error:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction could not be completed."}), 500


@app.post("/api/feedback")
def feedback():
    payload = request.get_json(silent=True) or {}
    prediction_id = payload.get("prediction_id")
    original_message = str(payload.get("message", "")).strip()
    predicted_label = str(payload.get("predicted_label", "")).lower()
    corrected_label = str(payload.get("corrected_label", "")).lower()

    if not original_message:
        return jsonify({"error": "Original message is required."}), 400
    if predicted_label not in {"spam", "legitimate"}:
        return jsonify({"error": "Invalid predicted label."}), 400
    if corrected_label not in {"spam", "legitimate"}:
        return jsonify({"error": "Corrected label must be spam or legitimate."}), 400
    if predicted_label == corrected_label:
        return jsonify({"error": "Corrected label differs from the predicted label."}), 400

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO feedback (
                prediction_id, original_message, predicted_label,
                corrected_label, status
            ) VALUES (?, ?, ?, ?, 'pending')
            """,
            (
                prediction_id if isinstance(prediction_id, int) else None,
                original_message,
                predicted_label,
                corrected_label,
            ),
        )
    return jsonify({"status": "submitted"})


@app.get("/api/history")
def history():
    limit = request.args.get("limit", 20, type=int)
    limit = max(1, min(limit, 100))
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return jsonify([dict(row) for row in rows])


@app.get("/api/dashboard")
def dashboard():
    with get_connection() as connection:
        totals = connection.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN predicted_label = 'spam' THEN 1 ELSE 0 END) AS spam,
                SUM(CASE WHEN predicted_label = 'legitimate' THEN 1 ELSE 0 END) AS legitimate
            FROM predictions
            """
        ).fetchone()
        recent = connection.execute(
            """
            SELECT id, message_type, predicted_label, confidence, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT 10
            """
        ).fetchall()
        feedback_counts = connection.execute(
            """
            SELECT status, COUNT(*) AS count
            FROM feedback
            GROUP BY status
            """
        ).fetchall()

    total = int(totals["total"] or 0)
    spam = int(totals["spam"] or 0)
    legitimate = int(totals["legitimate"] or 0)
    return jsonify(
        {
            "total": total,
            "spam": spam,
            "legitimate": legitimate,
            "spam_percentage":
                round((spam * 100.0 / total), 2) if total else 0,
            "recent": [dict(row) for row in recent],
            "feedback": {
                dict(row)["status"]: dict(row)["count"]
                for row in feedback_counts
            },
        }
    )


@app.get("/api/model-comparison")
def model_comparison():
    import csv

    path = PROJECT_ROOT / "models" / "model_comparison.csv"
    if not path.exists():
        return jsonify([])
    with path.open("r", encoding="utf-8", newline="") as file:
        return jsonify(list(csv.DictReader(file)))


@app.get("/api/model-status")
def model_status():
    selected_path = PROJECT_ROOT / "models" / "selected_model.json"
    test_path = PROJECT_ROOT / "models" / "selected_model_test_results.json"
    if not selected_path.exists() or not test_path.exists():
        return jsonify({"available": False})

    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    state_path = PROJECT_ROOT / "models" / "model_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("test_metrics_stale"):
            return jsonify(
                {
                    "available": False,
                    "metrics_stale": True,
                    "model": selected["model"].replace("_", " ").title(),
                }
            )

    test_results = json.loads(test_path.read_text(encoding="utf-8"))
    model_name = selected["model"].replace("_", " ").title()
    return jsonify(
        {
            "available": True,
            "model": model_name,
            "accuracy": round(float(test_results["accuracy"]) * 100, 2),
            "precision": round(float(test_results["precision"]) * 100, 2),
            "recall": round(float(test_results["recall"]) * 100, 2),
            "confusion_matrix": test_results["confusion_matrix"],
        }
    )


@app.get("/api/feedback")
def feedback_history():
    status = request.args.get("status")
    limit = request.args.get("limit", 50, type=int)
    limit = max(1, min(limit, 100))
    query = "SELECT * FROM feedback"
    parameters = []
    if status:
        query += " WHERE status = ?"
        parameters.append(status)
    query += " ORDER BY id DESC LIMIT ?"
    parameters.append(limit)
    with get_connection() as connection:
        rows = connection.execute(query, tuple(parameters)).fetchall()
    return jsonify([dict(row) for row in rows])


@app.post("/api/feedback/<int:feedback_id>/approve")
def approve_feedback(feedback_id: int):
    global predictor

    with model_retraining_lock:
        with get_connection() as connection:
            row = connection.execute(
                "SELECT id FROM feedback WHERE id = ?",
                (feedback_id,),
            ).fetchone()
            if row is None:
                return jsonify({"error": "Feedback record not found."}), 404
            connection.execute(
                "UPDATE feedback SET status = 'approved' WHERE id = ?",
                (feedback_id,),
            )

        try:
            training_result = retrain_approved_feedback()
            predictor = SpamPredictor()
        except Exception:
            app.logger.exception("Model retraining after feedback approval failed")
            return jsonify(
                {
                    "error": (
                        "Feedback was approved, but model retraining failed. "
                        "Check the server logs."
                    )
                }
            ), 500

    return jsonify(
        {
            "status": "approved",
            "id": feedback_id,
            "model_updated": True,
            **training_result,
        }
    )


@app.post("/api/feedback/<int:feedback_id>/reject")
def reject_feedback(feedback_id: int):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id FROM feedback WHERE id = ?",
            (feedback_id,),
        ).fetchone()
        if row is None:
            return jsonify({"error": "Feedback record not found."}), 404
        connection.execute(
            "UPDATE feedback SET status = 'rejected' WHERE id = ?",
            (feedback_id,),
        )
    return jsonify({"status": "rejected", "id": feedback_id})


if __name__ == "__main__":
    app.run(debug=True)
