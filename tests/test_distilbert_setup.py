import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DistilBertSetupTests(unittest.TestCase):
    def test_training_script_exists(self) -> None:
        self.assertTrue((PROJECT_ROOT / "src" / "train_distilbert.py").exists())

    def test_evaluation_script_exists(self) -> None:
        self.assertTrue((PROJECT_ROOT / "src" / "evaluate_distilbert.py").exists())

    def test_dependencies_are_declared(self) -> None:
        requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("torch", requirements)
        self.assertIn("transformers", requirements)


if __name__ == "__main__":
    unittest.main()
