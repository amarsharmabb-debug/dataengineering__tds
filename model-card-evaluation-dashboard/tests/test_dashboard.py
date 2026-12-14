import os
import unittest
from src.dataset import load_imbalanced_dataset
from src.models import train_imbalanced_classifiers
from src.evaluate import build_model_card_evaluation
from src.dashboard_builder import build_interactive_html_dashboard, save_static_dashboard_png


class TestModelCardDashboard(unittest.TestCase):
    def test_end_to_end_imbalanced_evaluation_and_dashboard_files(self):
        splits, meta = load_imbalanced_dataset(use_openml=False, seed=42)
        self.assertLess(meta["positive_rate_pct"], 5.0)

        X_train, y_train = splits["train"]
        X_test, y_test = splits["test"]
        raw = train_imbalanced_classifiers(X_train, y_train, X_test, seed=42)
        cards = build_model_card_evaluation(y_test, raw)

        self.assertEqual(len(cards), 3)
        for card in cards.values():
            self.assertGreater(card["roc_auc"], 0.80)
            self.assertGreater(card["default_metrics"]["recall"], 0.50)

        html_out = build_interactive_html_dashboard(cards, meta, output_path="outputs/test_dashboard.html")
        png_out = save_static_dashboard_png(cards, meta, output_path="outputs/test_summary.png")
        self.assertTrue(os.path.exists(html_out))
        self.assertTrue(os.path.exists(png_out))


if __name__ == "__main__":
    unittest.main()
