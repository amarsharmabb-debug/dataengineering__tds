from typing import Dict, List
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, object]:
    """
    Computes Expected Calibration Error (ECE), Maximum Calibration Error (MCE),
    and per-bin statistics for reliability diagrams.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_data: List[dict] = []
    n_total = len(y_true)

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob > low) & (y_prob <= high)

        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(y_prob[mask]))
            emp_acc = float(np.mean(y_true[mask]))
            gap = abs(emp_acc - avg_conf)
            ece += (count / n_total) * gap
            mce = max(mce, gap)
        else:
            avg_conf = float((low + high) / 2.0)
            emp_acc = None
            gap = 0.0

        bins_data.append({
            "bin_index": i,
            "lower": round(float(low), 3),
            "upper": round(float(high), 3),
            "count": count,
            "mean_predicted_prob": round(avg_conf, 4),
            "empirical_positive_rate": round(emp_acc, 4) if emp_acc is not None else None,
            "abs_gap": round(float(gap), 4),
        })

    return {
        "ece": round(float(ece), 5),
        "mce": round(float(mce), 5),
        "bins": bins_data,
    }


def evaluate_probability_model(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, object]:
    cal_stats = compute_expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
        "log_loss": round(float(log_loss(y_true, np.clip(y_prob, 1e-12, 1 - 1e-12))), 5),
        "ece": cal_stats["ece"],
        "mce": cal_stats["mce"],
        "bins": cal_stats["bins"],
    }
