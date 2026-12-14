import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import load_imbalanced_dataset
from src.models import train_imbalanced_classifiers
from src.evaluate import build_model_card_evaluation
from src.dashboard_builder import save_static_dashboard_png, build_interactive_html_dashboard


def main(use_openml: bool = True):
    splits, dataset_meta = load_imbalanced_dataset(use_openml=use_openml, seed=42)
    X_train, y_train = splits["train"]
    X_test, y_test = splits["test"]

    print("=" * 86)
    print(f"DATASET: {dataset_meta['name']}")
    print(f"Total: {dataset_meta['total_samples']:,} | Positive Rate: {dataset_meta['positive_rate_pct']}% | Ratio: {dataset_meta['imbalance_ratio']}")
    print("=" * 86)

    raw_results = train_imbalanced_classifiers(X_train, y_train, X_test, seed=42)
    cards = build_model_card_evaluation(y_test, raw_results)

    print(f"{'Model Name':<36} | {'Precision':>9} | {'Recall':>8} | {'F1-Score':>8} | {'ROC-AUC':>8} | {'PR-AUC':>8}")
    print("-" * 88)
    for card in cards.values():
        m = card["default_metrics"]
        print(
            f"{card['model_name']:<36} | "
            f"{m['precision']:>9.4f} | "
            f"{m['recall']:>8.4f} | "
            f"{m['f1_score']:>8.4f} | "
            f"{card['roc_auc']:>8.4f} | "
            f"{card['pr_auc']:>8.4f}"
        )

    png_path = save_static_dashboard_png(cards, dataset_meta, output_path="outputs/dashboard_summary.png")
    html_path = build_interactive_html_dashboard(cards, dataset_meta, output_path="outputs/model_card_dashboard.html")

    json_path = os.path.join("outputs", "model_cards.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"dataset": dataset_meta, "model_cards": cards}, f, indent=2)

    print("\n" + "=" * 86)
    print(f"Interactive HTML Dashboard -> {html_path}")
    print(f"Static PNG Visual Summary  -> {png_path}")
    print(f"Model Card JSON Metadata   -> {json_path}")
    print("=" * 86)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Model Card Evaluation Dashboard")
    parser.add_argument("--offline", action="store_true", help="Skip OpenML download and use offline imbalanced dataset")
    args = parser.parse_args()
    main(use_openml=not args.offline)
