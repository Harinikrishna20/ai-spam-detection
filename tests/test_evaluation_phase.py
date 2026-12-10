import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EvaluationPhaseTests(unittest.TestCase):
    def test_model_comparison_script_exists(self) -> None:
        self.assertTrue((PROJECT_ROOT / "src" / "compare_models.py").exists())

    def test_visualization_script_exists(self) -> None:
        self.assertTrue(
            (PROJECT_ROOT / "src" / "generate_evaluation_visuals.py").exists()
        )

    def test_phase_four_results_exist(self) -> None:
        path = PROJECT_ROOT / "models" / "model_validation_results.csv"
        self.assertTrue(path.exists())

    def test_test_results_are_real_json_values(self) -> None:
        path = PROJECT_ROOT / "models" / "selected_model_test_results.json"
        self.assertTrue(path.exists())
        result = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreater(result["accuracy"], 0)
        self.assertLessEqual(result["accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
