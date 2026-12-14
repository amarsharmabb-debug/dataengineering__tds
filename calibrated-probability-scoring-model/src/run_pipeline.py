import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data import load_risk_dataset
from src.models import build_and_calibrate_models
from src.metrics import evaluate_probability_model
from src.visualize import plot_reliability_diagrams, plot_ece_brier_comparison


def main():
    splits = load_risk_dataset(n_samples=5000, n_features=20, seed=42)
    X_train, y_train = splits["train"]
    X_calib, y_calib = splits["calib"]
    X_test, y_test = splits["test"]

    print("=" * 88)
    print("CALIBRATED PROBABILITY SCORING PIPELINE")
    print(f"Splits -> Train: {len(y_train)} | Calibration: {len(y_calib)} | Test: {len(y_test)}")
    print("=" * 88)

    model_outputs = build_and_calibrate_models(X_train, y_train, X_calib, y_calib, X_test, seed=42)
    all_results = {}
    serializable_summary = {}

    for m_key, m_data in model_outputs.items():
        all_results[m_key] = {
            "display_name": m_data["display_name"],
            "raw_probs": m_data["test_probs"],
            "metrics": {},
        }
        serializable_summary[m_key] = {
            "display_name": m_data["display_name"],
            "metrics": {},
        }

        print(f"\n>>> {m_data['display_name']}")
        print(f"{'Method':<24} | {'ROC-AUC':>8} | {'ECE (↓)':>9} | {'MCE (↓)':>9} | {'Brier (↓)':>9} | {'LogLoss (↓)':>11}")
        print("-" * 84)

        for method_key, probs in m_data["test_probs"].items():
            eval_dict = evaluate_probability_model(y_test, probs, n_bins=10)
            all_results[m_key]["metrics"][method_key] = eval_dict
            serializable_summary[m_key]["metrics"][method_key] = {
                k: v for k, v in eval_dict.items() if k != "bins"
            }

            print(
                f"{method_key:<24} | "
                f"{eval_dict['roc_auc']:>8.4f} | "
                f"{eval_dict['ece']:>9.4f} | "
                f"{eval_dict['mce']:>9.4f} | "
                f"{eval_dict['brier_score']:>9.4f} | "
                f"{eval_dict['log_loss']:>11.4f}"
            )

    rel_plot = plot_reliability_diagrams(all_results, output_dir="outputs")
    ece_plot = plot_ece_brier_comparison(all_results, output_dir="outputs")

    os.makedirs("outputs", exist_ok=True)
    report_json = os.path.join("outputs", "calibration_report.json")
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(serializable_summary, f, indent=2)

    print("\n" + "=" * 88)
    print(f"Saved Reliability Diagrams -> {rel_plot}")
    print(f"Saved ECE Comparison Chart -> {ece_plot}")
    print(f"Saved Metrics Summary JSON -> {report_json}")
    print("=" * 88)


if __name__ == "__main__":
    main()
