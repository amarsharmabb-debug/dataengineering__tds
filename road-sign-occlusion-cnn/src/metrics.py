from typing import Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def compute_multitask_metrics(
    sign_preds: np.ndarray,
    sign_targets: np.ndarray,
    occ_probs: np.ndarray,
    occ_targets: np.ndarray,
    occ_threshold: float = 0.50,
) -> Dict[str, object]:
    """
    Computes safety-critical evaluation metrics for both heads:
      - Sign classification accuracy overall, on clear signs, and on occluded signs
      - Occlusion detection Precision, Recall (Sensitivity), F1-Score, ROC-AUC, and Confusion Matrix
    """
    occ_preds = (occ_probs >= occ_threshold).astype(np.int32)
    occ_true = occ_targets.astype(np.int32)

    overall_sign_acc = float(accuracy_score(sign_targets, sign_preds))
    clear_mask = occ_true == 0
    occ_mask = occ_true == 1

    clear_sign_acc = float(accuracy_score(sign_targets[clear_mask], sign_preds[clear_mask])) if np.any(clear_mask) else 0.0
    occluded_sign_acc = float(accuracy_score(sign_targets[occ_mask], sign_preds[occ_mask])) if np.any(occ_mask) else 0.0

    occ_precision = float(precision_score(occ_true, occ_preds, zero_division=0))
    occ_recall = float(recall_score(occ_true, occ_preds, zero_division=0))
    occ_f1 = float(f1_score(occ_true, occ_preds, zero_division=0))

    try:
        occ_auc = float(roc_auc_score(occ_true, occ_probs))
    except ValueError:
        occ_auc = 0.0

    cm = confusion_matrix(occ_true, occ_preds, labels=[0, 1]).tolist()

    return {
        "sign_accuracy_overall": round(overall_sign_acc, 4),
        "sign_accuracy_clear": round(clear_sign_acc, 4),
        "sign_accuracy_occluded": round(occluded_sign_acc, 4),
        "occlusion_precision": round(occ_precision, 4),
        "occlusion_recall": round(occ_recall, 4),
        "occlusion_f1": round(occ_f1, 4),
        "occlusion_roc_auc": round(occ_auc, 4),
        "occlusion_confusion_matrix": cm,
    }
