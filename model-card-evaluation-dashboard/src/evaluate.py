from typing import Dict, Any, List
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)


def compute_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def build_model_card_evaluation(
    y_true: np.ndarray,
    model_results: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Computes threshold-independent metrics (ROC-AUC, PR-AUC), curve coordinates,
    and a full sweep of thresholds (0.10 to 0.90) for interactive dashboard exploration.
    """
    evaluated_cards: Dict[str, Dict[str, Any]] = {}
    thresholds = [round(t, 2) for t in np.arange(0.10, 0.91, 0.05)]

    for key, data in model_results.items():
        y_prob = data["y_prob"]
        roc_auc = round(float(roc_auc_score(y_true, y_prob)), 4)
        pr_auc = round(float(average_precision_score(y_true, y_prob)), 4)

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)

        roc_step = max(1, len(fpr) // 120)
        pr_step = max(1, len(prec_curve) // 120)

        sweep: List[Dict[str, Any]] = [
            compute_threshold_metrics(y_true, y_prob, t) for t in thresholds
        ]
        default_metrics = compute_threshold_metrics(y_true, y_prob, 0.50)

        evaluated_cards[key] = {
            "model_name": data["model_name"],
            "short_name": data["short_name"],
            "imbalance_strategy": data["imbalance_strategy"],
            "model_card_notes": data["model_card_notes"],
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "default_metrics": default_metrics,
            "threshold_sweep": sweep,
            "roc_curve": {
                "fpr": [round(float(x), 4) for x in fpr[::roc_step]] + [1.0],
                "tpr": [round(float(x), 4) for x in tpr[::roc_step]] + [1.0],
            },
            "pr_curve": {
                "recall": [round(float(x), 4) for x in rec_curve[::pr_step]],
                "precision": [round(float(x), 4) for x in prec_curve[::pr_step]],
            },
        }

    return evaluated_cards
