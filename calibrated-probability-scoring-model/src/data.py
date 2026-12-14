import numpy as np
from typing import Dict, Tuple
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_risk_dataset(
    n_samples: int = 5000,
    n_features: int = 20,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Generates a realistic non-linear risk scoring dataset (~28% positive class) and partitions it
    into strict Train (50%), Calibration (25%), and Hold-Out Test (25%) sets with leak-free scaling.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=10,
        n_redundant=4,
        n_clusters_per_class=3,
        weights=[0.72, 0.28],
        flip_y=0.04,
        class_sep=1.1,
        random_state=seed,
    )

    # Inject mild non-linear feature interactions so tree models outperform linear models in ranking
    X[:, 0] = X[:, 0] + 0.6 * np.sin(X[:, 1] * 1.5)
    X[:, 2] = X[:, 2] * (1.0 + 0.35 * (X[:, 3] > 0).astype(float))

    # 50% Train, 50% Temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.50, stratify=y, random_state=seed
    )
    # Split Temp equally into 25% Calibration and 25% Test
    X_calib, X_test, y_calib, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_calib = scaler.transform(X_calib)
    X_test = scaler.transform(X_test)

    return {
        "train": (X_train, y_train),
        "calib": (X_calib, y_calib),
        "test": (X_test, y_test),
    }
