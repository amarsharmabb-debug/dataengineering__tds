import unittest
import pandas as pd
from detector import run_isolation_forest


class TestIsolationForestDetector(unittest.TestCase):
    def test_detects_clear_outliers(self):
        df = pd.read_csv("sample_data/credit_transactions.csv")
        res = run_isolation_forest(df, contamination=0.15, n_estimators=100)
        self.assertEqual(res["total_points"], len(df))
        self.assertGreaterEqual(res["anomaly_count"], 3)
        top_amounts = [r["transaction_amount"] for r in res["top_anomalies"]]
        self.assertIn(2190.5, top_amounts)


if __name__ == "__main__":
    unittest.main()
