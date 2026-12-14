import os
from typing import Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_learning_curves(results: Dict[str, dict], output_dir: str = "outputs") -> str:
    """
    Generates side-by-side Train vs. Validation Loss and Accuracy curves across all model variants.
    """
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140)
    axes = axes.ravel()

    titles = {
        "baseline": "1. Baseline (No Regularization — Overfits)",
        "l2_regularized": "2. L2 Weight Decay (alpha=0.05)",
        "dropout_regularized": "3. Inverted Dropout (p=0.35)",
        "l2_dropout_early_stopping": "4. L2 + Dropout + Early Stopping",
    }

    for idx, (key, data) in enumerate(results.items()):
        ax = axes[idx]
        hist = data["history"]
        epochs = range(1, len(hist["train_loss"]) + 1)

        ax.plot(epochs, hist["train_loss"], label="Train Log-Loss", color="#1f77b4", linewidth=2)
        ax.plot(epochs, hist["val_loss"], label="Validation Log-Loss", color="#d62728", linewidth=2, linestyle="--")

        if hist.get("stopped_early"):
            best_ep = hist["best_epoch"]
            ax.axvline(best_ep, color="#2ca02c", linestyle=":", linewidth=1.8, label=f"Best Checkpoint (Ep {best_ep})")

        test_acc = data["test_metrics"]["accuracy"] * 100
        test_loss = data["test_metrics"]["loss"]
        ax.set_title(f"{titles.get(key, key)}\nTest Acc: {test_acc:.2f}% | Test Loss: {test_loss:.4f}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Binary Cross-Entropy Loss")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5)

    plt.suptitle("Regularization Experiment: Training vs. Validation Learning Curves", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_dir, "learning_curves_comparison.png")
    plt.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_generalization_summary(results: Dict[str, dict], output_dir: str = "outputs") -> str:
    """
    Generates a grouped bar chart comparing Train, Validation, and Test accuracy to visualize the generalization gap.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = ["Baseline", "L2 Decay", "Dropout", "L2+Dropout+ES"]
    keys = ["baseline", "l2_regularized", "dropout_regularized", "l2_dropout_early_stopping"]

    train_accs = [results[k]["train_metrics"]["accuracy"] * 100 for k in keys]
    val_accs = [results[k]["val_metrics"]["accuracy"] * 100 for k in keys]
    test_accs = [results[k]["test_metrics"]["accuracy"] * 100 for k in keys]

    x = range(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=140)
    ax.bar([i - width for i in x], train_accs, width=width, label="Train Accuracy", color="#4c78a8")
    ax.bar(x, val_accs, width=width, label="Validation Accuracy", color="#f58518")
    ax.bar([i + width for i in x], test_accs, width=width, label="Test Accuracy (Unseen)", color="#54a24b")

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Generalization Comparison Across Splits", fontsize=12.5, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(60, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    for i in x:
        gap = train_accs[i] - test_accs[i]
        ax.text(i + width, test_accs[i] + 0.8, f"{test_accs[i]:.1f}%\n(Gap:{gap:.1f}%)", ha="center", fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "generalization_gap_comparison.png")
    plt.savefig(out_path)
    plt.close(fig)
    return out_path
