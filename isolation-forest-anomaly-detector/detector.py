from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def run_isolation_forest(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    contamination: float = 0.05,
    n_estimators: int = 100,
    random_state: int = 42,
) -> Dict[str, Any]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError("Dataset must contain at least two numeric columns for scatter visualization.")

    if feature_cols:
        selected = [c for c in feature_cols if c in numeric_cols]
        if len(selected) < 2:
            selected = numeric_cols
    else:
        selected = numeric_cols

    clean_df = df.dropna(subset=selected).copy()
    if len(clean_df) < 5:
        raise ValueError("Dataset must contain at least 5 valid non-null numeric rows.")

    X = clean_df[selected].to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    contamination = float(np.clip(contamination, 0.005, 0.49))
    n_estimators = int(np.clip(n_estimators, 10, 500))

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    preds = model.fit_predict(X_scaled)
    raw_scores = model.decision_function(X_scaled)

    inverted = -raw_scores
    min_s, max_s = float(inverted.min()), float(inverted.max())
    norm_scores = (inverted - min_s) / (max_s - min_s) if (max_s - min_s) > 1e-12 else np.zeros_like(inverted)

    clean_df["is_anomaly"] = (preds == -1)
    clean_df["anomaly_label"] = np.where(preds == -1, "Anomaly", "Normal")
    clean_df["decision_score"] = np.round(raw_scores, 4)
    clean_df["anomaly_risk_score"] = np.round(norm_scores, 4)

    anomaly_count = int(clean_df["is_anomaly"].sum())
    total_count = int(len(clean_df))

    top_anomalies = (
        clean_df[clean_df["is_anomaly"]]
        .sort_values(by="anomaly_risk_score", ascending=False)
        .head(25)
        .to_dict(orient="records")
    )

    return {
        "numeric_columns": numeric_cols,
        "selected_features": selected,
        "total_points": total_count,
        "anomaly_count": anomaly_count,
        "normal_count": total_count - anomaly_count,
        "anomaly_rate_pct": round((anomaly_count / total_count) * 100.0, 2),
        "parameters": {"contamination": contamination, "n_estimators": n_estimators},
        "records": clean_df.to_dict(orient="records"),
        "top_anomalies": top_anomalies,
    }
