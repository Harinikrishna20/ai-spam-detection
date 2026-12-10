import unittest
from unittest.mock import patch

from src.app import app
import src.app as app_module


class Phase8Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()

    def test_dashboard_page_exists(self) -> None:
        self.assertEqual(self.client.get("/dashboard").status_code, 200)

    def test_dashboard_api_exists(self) -> None:
        response = self.client.get("/api/dashboard")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("total", data)
        self.assertIn("spam_percentage", data)

    def test_comparison_page_exists(self) -> None:
        self.assertEqual(self.client.get("/comparison").status_code, 200)

    def test_feedback_page_exists(self) -> None:
        self.assertEqual(self.client.get("/feedback").status_code, 200)

    def test_feedback_history_api_exists(self) -> None:
        self.assertEqual(self.client.get("/api/feedback").status_code, 200)

    def test_approving_feedback_triggers_model_retraining(self) -> None:
        class FakeCursor:
            def fetchone(self):
                return {"id": 42}

        class FakeConnection:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, *args):
                return FakeCursor()

        original_predictor = app_module.predictor
        self.addCleanup(setattr, app_module, "predictor", original_predictor)
        with (
            patch("src.app.get_connection", return_value=FakeConnection()),
            patch(
                "src.app.retrain_approved_feedback",
                return_value={"model": "random_forest", "approved_examples": 1},
            ) as retrain,
            patch("src.app.SpamPredictor", return_value=object()),
        ):
            response = self.client.post("/api/feedback/42/approve")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["model_updated"])
        retrain.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
