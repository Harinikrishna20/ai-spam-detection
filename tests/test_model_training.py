import unittest

from src.train_model import build_models


class ModelTrainingTests(unittest.TestCase):
    def test_all_five_models_are_created(self) -> None:
        models = build_models()
        self.assertEqual(
            set(models),
            {
                "naive_bayes",
                "logistic_regression",
                "linear_svm",
                "random_forest",
                "xgboost",
            },
        )

    def test_models_are_independent_instances(self) -> None:
        first = build_models()
        second = build_models()
        for name in first:
            self.assertIsNot(first[name], second[name])


if __name__ == "__main__":
    unittest.main()
