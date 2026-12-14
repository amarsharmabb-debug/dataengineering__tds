import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import generate_noisy_classification_dataset, stratified_train_val_test_split
from src.neural_net import RegularizedMLP
from src.plotting import plot_learning_curves, plot_generalization_summary


def run_all_experiments():
    X, y = generate_noisy_classification_dataset(n_samples=1500, n_features=20, seed=42)
    splits = stratified_train_val_test_split(X, y, val_ratio=0.20, test_ratio=0.20, seed=42)

    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    configs = {
        "baseline": {
            "label": "Baseline (Unregularized)",
            "l2_lambda": 0.0,
            "dropout_rate": 0.0,
            "epochs": 120,
            "patience": None,
        },
        "l2_regularized": {
            "label": "L2 Weight Decay (alpha=0.05)",
            "l2_lambda": 0.05,
            "dropout_rate": 0.0,
            "epochs": 120,
            "patience": None,
        },
        "dropout_regularized": {
            "label": "Inverted Dropout (p=0.35)",
            "l2_lambda": 0.0,
            "dropout_rate": 0.35,
            "epochs": 120,
            "patience": None,
        },
        "l2_dropout_early_stopping": {
            "label": "L2 (0.02) + Dropout (0.25) + Early Stopping",
            "l2_lambda": 0.02,
            "dropout_rate": 0.25,
            "epochs": 120,
            "patience": 12,
        },
    }

    results = {}
    architecture = [X_train.shape[1], 128, 64, 32, 1]

    print("=" * 84)
    print("RUNNING NEURAL NETWORK VALIDATION & REGULARIZATION SUITE")
    print(f"Dataset Split: Train={len(y_train)} | Val={len(y_val)} | Test={len(y_test)} | Features={X_train.shape[1]}")
    print("=" * 84)

    for key, cfg in configs.items():
        model = RegularizedMLP(
            layer_dims=architecture,
            l2_lambda=cfg["l2_lambda"],
            dropout_rate=cfg["dropout_rate"],
            learning_rate=0.003,
            seed=42,
        )
        history = model.fit(
            X_train,
            y_train,
            X_val,
            y_val,
            epochs=cfg["epochs"],
            batch_size=64,
            early_stopping_patience=cfg["patience"],
        )

        train_metrics = model.evaluate(X_train, y_train)
        val_metrics = model.evaluate(X_val, y_val)
        test_metrics = model.evaluate(X_test, y_test)

        results[key] = {
            "label": cfg["label"],
            "hyperparameters": cfg,
            "history": history,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "generalization_gap_acc": round((train_metrics["accuracy"] - test_metrics["accuracy"]) * 100, 2),
        }

        print(f"\n[{cfg['label']}]")
        print(f"  Epochs Run : {len(history['train_loss'])} (Best Epoch: {history['best_epoch']}, Early Stopped: {history['stopped_early']})")
        print(f"  Train      : Acc = {train_metrics['accuracy']*100:6.2f}% | Loss = {train_metrics['loss']:.4f}")
        print(f"  Validation : Acc = {val_metrics['accuracy']*100:6.2f}% | Loss = {val_metrics['loss']:.4f}")
        print(f"  Test       : Acc = {test_metrics['accuracy']*100:6.2f}% | Loss = {test_metrics['loss']:.4f}")
        print(f"  Gen. Gap   : {results[key]['generalization_gap_acc']:.2f}% (Train Acc - Test Acc)")

    curves_path = plot_learning_curves(results, output_dir="outputs")
    bars_path = plot_generalization_summary(results, output_dir="outputs")

    json_path = os.path.join("outputs", "experiment_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 84)
    print(f"Saved learning curve plot   -> {curves_path}")
    print(f"Saved generalization chart  -> {bars_path}")
    print(f"Saved JSON metrics summary  -> {json_path}")
    print("=" * 84)


if __name__ == "__main__":
    run_all_experiments()
