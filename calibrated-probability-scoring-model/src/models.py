from typing import Dict, Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression


class PlattCalibrator:
    """
    Platt Scaling (Logistic Sigmoid Calibration) fitted on hold-out calibration logits/probabilities.
    Maps uncalibrated probabilities p -> logit(p) -> calibrated probability via 1D Logistic Regression.
    """

    def __init__(self):
        self.lr = LogisticRegression(C=1e5, solver="lbfgs")

    @staticmethod
    def _to_logits(probs: np.ndarray) -> np.ndarray:
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, uncal_probs: np.ndarray, y_calib: np.ndarray) -> "PlattCalibrator":
        self.lr.fit(self._to_logits(uncal_probs), y_calib)
        return self

    def predict_proba(self, uncal_probs: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(self._to_logits(uncal_probs))[:, 1]


class IsotonicCalibrator:
    """
    Non-parametric Monotonic Isotonic Regression calibrator fitted on hold-out calibration data.
    """

    def __init__(self):
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, uncal_probs: np.ndarray, y_calib: np.ndarray) -> "IsotonicCalibrator":
        self.iso.fit(uncal_probs, y_calib)
        return self

    def predict_proba(self, uncal_probs: np.ndarray) -> np.ndarray:
        return self.iso.predict(uncal_probs)


def build_and_calibrate_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_calib: np.ndarray,
    y_calib: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """
    Trains three base classifiers and produces Uncalibrated, Platt-Scaled, and Isotonic-Calibrated
    probability predictions on the unseen test set.
    """
    base_models = {
        "logistic_regression": {
            "display_name": "Logistic Regression",
            "estimator": LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
        },
        "random_forest": {
            "display_name": "Random Forest (200 Trees)",
            "estimator": RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=seed, n_jobs=-1
            ),
        },
        "gradient_boosting": {
            "display_name": "Gradient Boosting",
            "estimator": GradientBoostingClassifier(
                n_estimators=180, learning_rate=0.08, max_depth=4, random_state=seed
            ),
        },
    }

    outputs: Dict[str, Dict[str, Any]] = {}

    for key, info in base_models.items():
        clf = info["estimator"]
        clf.fit(X_train, y_train)

        calib_uncal = clf.predict_proba(X_calib)[:, 1]
        test_uncal = clf.predict_proba(X_test)[:, 1]

        platt = PlattCalibrator().fit(calib_uncal, y_calib)
        test_platt = platt.predict_proba(test_uncal)

        iso = IsotonicCalibrator().fit(calib_uncal, y_calib)
        test_iso = iso.predict_proba(test_uncal)

        outputs[key] = {
            "display_name": info["display_name"],
            "test_probs": {
                "uncalibrated": test_uncal,
                "platt_sigmoid": test_platt,
                "isotonic": test_iso,
            },
        }

    return outputs
