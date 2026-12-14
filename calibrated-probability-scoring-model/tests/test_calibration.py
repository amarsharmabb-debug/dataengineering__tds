import unittest
import numpy as np
from src.data import load_risk_dataset
from src.metrics import compute_expected_calibration_error, evaluate_probability_model
from src.models import PlattCalibrator, IsotonicCalibrator, build_and_calibrate_models


class TestProbabilityCalibration(unittest.TestCase):
    def test_perfect_calibration_zero_ece(self):
        rng = np.random.default_rng(123)
        probs = np.repeat([0.15, 0.45, 0.85], 1000)
        y_true = rng.binomial(1, probs)
        stats = compute_expected_calibration_error(y_true, probs, n_bins=10)
        self.assertLess(stats["ece"], 0.025)

    def test_calibrators_reduce_random_forest_ece(self):
        splits = load_risk_dataset(n_samples=2400, n_features=16, seed=42)
        X_train, y_train = splits["train"]
        X_calib, y_calib = splits["calib"]
        X_test, y_test = splits["test"]

        outputs = build_and_calibrate_models(X_train, y_train, X_calib, y_calib, X_test, seed=42)
        rf_probs = outputs["random_forest"]["test_probs"]

        uncal_eval = evaluate_probability_model(y_test, rf_probs["uncalibrated"])
        platt_eval = evaluate_probability_model(y_test, rf_probs["platt_sigmoid"])
        iso_eval = evaluate_probability_model(y_test, rf_probs["isotonic"])

        self.assertLess(platt_eval["ece"], uncal_eval["ece"])
        self.assertLess(iso_eval["ece"], uncal_eval["ece"])
        # ROC-AUC ranking should remain preserved
        self.assertAlmostEqual(platt_eval["roc_auc"], uncal_eval["roc_auc"], places=3)

    def test_platt_and_isotonic_output_bounds(self):
        p_cal = np.linspace(0.05, 0.95, 100)
        y_cal = (p_cal > 0.5).astype(int)
        p_test = np.array([0.0, 0.2, 0.5, 0.8, 1.0])

        platt = PlattCalibrator().fit(p_cal, y_cal).predict_proba(p_test)
        iso = IsotonicCalibrator().fit(p_cal, y_cal).predict_proba(p_test)

        self.assertTrue(np.all((platt >= 0.0) & (platt <= 1.0)))
        self.assertTrue(np.all((iso >= 0.0) & (iso <= 1.0)))


if __name__ == "__main__":
    unittest.main()
