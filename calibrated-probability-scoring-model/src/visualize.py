import os
from typing import Dict, Any
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_reliability_diagrams(
    all_results: Dict[str, Dict[str, Any]],
    output_dir: str = "outputs",
) -> str:
    """
    Creates a 2x3 visual comparison grid:
      - Top row: Reliability Diagrams (Predicted Confidence vs. Empirical Positive Frequency)
      - Bottom row: Predicted Probability Distribution Histograms (Uncalibrated vs. Calibrated)
    """
    os.makedirs(output_dir, exist_ok=True)
    model_keys = ["logistic_regression", "random_forest", "gradient_boosting"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=150)

    styles = {
        "uncalibrated": {"label": "Uncalibrated", "color": "#d62728", "marker": "o", "ls": "--"},
        "platt_sigmoid": {"label": "Platt Scaling (Sigmoid)", "color": "#1f77b4", "marker": "s", "ls": "-"},
        "isotonic": {"label": "Isotonic Regression", "color": "#2ca02c", "marker": "^", "ls": "-."},
    }

    for col_idx, m_key in enumerate(model_keys):
        model_data = all_results[m_key]
        ax_rel = axes[0, col_idx]
        ax_hist = axes[1, col_idx]

        # Diagonal reference line for perfect calibration
        ax_rel.plot([0, 1], [0, 1], "k:", linewidth=1.6, label="Perfect Calibration")

        for method_key, st in styles.items():
            eval_info = model_data["metrics"][method_key]
            bins = eval_info["bins"]
            xs = [b["mean_predicted_prob"] for b in bins if b["empirical_positive_rate"] is not None]
            ys = [b["empirical_positive_rate"] for b in bins if b["empirical_positive_rate"] is not None]
            ece_val = eval_info["ece"]

            ax_rel.plot(
                xs,
                ys,
                marker=st["marker"],
                linestyle=st["ls"],
                color=st["color"],
                linewidth=2,
                markersize=6,
                label=f"{st['label']} (ECE={ece_val:.3f})",
            )

            probs = model_data["raw_probs"][method_key]
            ax_hist.hist(
                probs,
                bins=15,
                range=(0.0, 1.0),
                alpha=0.45,
                color=st["color"],
                edgecolor="black",
                linewidth=0.5,
                label=st["label"],
            )

        ax_rel.set_title(model_data["display_name"], fontsize=11.5, fontweight="bold")
        ax_rel.set_xlabel("Mean Predicted Probability")
        if col_idx == 0:
            ax_rel.set_ylabel("Empirical Fraction of Positives")
        ax_rel.set_xlim(-0.02, 1.02)
        ax_rel.set_ylim(-0.02, 1.02)
        ax_rel.grid(True, alpha=0.3)
        ax_rel.legend(loc="upper left", fontsize=8.2)

        ax_hist.set_xlabel("Predicted Probability Bin")
        if col_idx == 0:
            ax_hist.set_ylabel("Sample Count")
        ax_hist.set_xlim(-0.02, 1.02)
        ax_hist.grid(True, alpha=0.3)
        ax_hist.legend(loc="upper right", fontsize=8.2)

    plt.suptitle(
        "Uncalibrated vs. Calibrated Probability Scoring: Reliability Diagrams & Score Distributions",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_dir, "reliability_diagrams.png")
    plt.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_ece_brier_comparison(
    all_results: Dict[str, Dict[str, Any]],
    output_dir: str = "outputs",
) -> str:
    """
    Bar chart comparing Expected Calibration Error (ECE) before and after calibration across models.
    """
    os.makedirs(output_dir, exist_ok=True)
    model_keys = ["logistic_regression", "random_forest", "gradient_boosting"]
    labels = [all_results[k]["display_name"] for k in model_keys]

    ece_uncal = [all_results[k]["metrics"]["uncalibrated"]["ece"] for k in model_keys]
    ece_platt = [all_results[k]["metrics"]["platt_sigmoid"]["ece"] for k in model_keys]
    ece_iso = [all_results[k]["metrics"]["isotonic"]["ece"] for k in model_keys]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    b1 = ax.bar(x - width, ece_uncal, width, label="Uncalibrated", color="#d62728")
    b2 = ax.bar(x, ece_platt, width, label="Platt Scaling (Sigmoid)", color="#1f77b4")
    b3 = ax.bar(x + width, ece_iso, width, label="Isotonic Regression", color="#2ca02c")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.0015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_ylabel("Expected Calibration Error (ECE) — Lower is Better")
    ax.set_title("Impact of Probability Calibration on Expected Calibration Error (ECE)", fontsize=12.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(ece_uncal) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(output_dir, "ece_comparison_bar.png")
    plt.savefig(out_path)
    plt.close(fig)
    return out_path
