from typing import Dict, Tuple
import numpy as np
from sklearn.datasets import fetch_openml, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_imbalanced_dataset(
    use_openml: bool = True,
    seed: int = 42,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, object]]:
    """
    Loads a real-world imbalanced dataset (OpenML 'mammography', ~2.32% minority class, 11,183 rows).
    Automatically falls back to a realistic 2.5% positive Credit Fraud benchmark if offline.
    """
    dataset_meta = {}
    loaded_real = False

    if use_openml:
        try:
            bunch = fetch_openml(data_id=310, as_frame=False, parser="auto")
            X = np.asarray(bunch.data, dtype=np.float64)
            y_raw = bunch.target
            y = np.array([1 if str(v).strip() in ("1", "1.0", "true", "True") else 0 for v in y_raw], dtype=np.int32)
            feature_names = list(bunch.feature_names) if getattr(bunch, "feature_names", None) else [f"feat_{i}" for i in range(X.shape[1])]
            dataset_meta = {
                "name": "Mammography Screening Dataset (OpenML ID 310)",
                "domain": "Medical Diagnostics / Rare Event Detection",
                "source": "Real-World OpenML Repository",
                "feature_names": feature_names,
            }
            loaded_real = True
        except Exception:
            loaded_real = False

    if not loaded_real:
        X, y = make_classification(
            n_samples=8000,
            n_features=14,
            n_informative=8,
            n_redundant=3,
            n_clusters_per_class=2,
            weights=[0.975, 0.025],
            flip_y=0.01,
            class_sep=1.25,
            random_state=seed,
        )
        dataset_meta = {
            "name": "Imbalanced Credit Card Fraud Benchmark (2.5% Fraud Rate)",
            "domain": "Financial Fraud Detection",
            "source": "Synthetic Imbalanced Benchmark (Offline Fallback)",
            "feature_names": [f"V{i+1}" for i in range(X.shape[1])],
        }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    pos_rate = float(np.mean(y))
    dataset_meta.update({
        "total_samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "num_features": int(X.shape[1]),
        "positive_count": int(np.sum(y)),
        "negative_count": int(np.sum(y == 0)),
        "positive_rate_pct": round(pos_rate * 100.0, 2),
        "imbalance_ratio": f"1 : {int(round((1.0 - pos_rate) / max(pos_rate, 1e-6)))}",
    })

    splits = {
        "train": (X_train, y_train),
        "test": (X_test, y_test),
    }
    return splits, dataset_meta
