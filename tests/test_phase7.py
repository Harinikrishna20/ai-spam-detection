import unittest

from src.app import app


class Phase7Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()

    def test_empty_prediction_is_rejected(self) -> None:
        response = self.client.post("/api/predict", json={"message": "", "message_type": "sms"})
        self.assertEqual(response.status_code, 400)

    def test_home_page_returns_html(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Stop spam before it", response.data)

    def test_invalid_message_type_is_rejected(self) -> None:
        response = self.client.post(
            "/api/predict",
            json={"message": "Hello", "message_type": "other"},
        )
        self.assertEqual(response.status_code, 400)

    def test_valid_prediction_is_stored(self) -> None:
        response = self.client.post(
            "/api/predict",
            json={"message": "Win a free cash prize now", "message_type": "sms"},
        )
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertIn(result["classification"], {"Spam", "Legitimate"})
        self.assertIn("explanations", result)


if __name__ == "__main__":
    unittest.main()
