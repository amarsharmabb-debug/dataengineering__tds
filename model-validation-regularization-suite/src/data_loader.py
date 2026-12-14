import numpy as np
from typing import Tuple, Dict


def generate_noisy_classification_dataset(
    n_samples: int = 1500,
    n_features: int = 20,
    noise_std: float = 0.65,
    label_flip_rate: float = 0.08,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a challenging non-linear binary classification dataset with informative features,
    redundant/noise features, Gaussian feature noise, and random label flips to expose overfitting.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features))

    # Non-linear ground-truth decision signal using first 8 features
    signal = (
        1.8 * np.sin(X[:, 0] * 1.5)
        + 1.4 * (X[:, 1] ** 2 - 1.0)
        - 1.6 * X[:, 2] * X[:, 3]
        + 1.2 * np.tanh(X[:, 4] + X[:, 5])
        - 1.1 * X[:, 6]
        + 0.9 * np.cos(X[:, 7])
    )
    signal += rng.normal(0.0, noise_std, size=n_samples)
    y = (signal > 0.0).astype(np.float64)

    # Flip a small percentage of labels to simulate real-world annotation noise
    flip_mask = rng.random(n_samples) < label_flip_rate
    y[flip_mask] = 1.0 - y[flip_mask]

    return X, y


def stratified_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Performs a stratified 60/20/20 split and fits z-score normalization strictly on the training set.
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for cls in [0.0, 1.0]:
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n_total = len(cls_indices)
        n_test = int(round(n_total * test_ratio))
        n_val = int(round(n_total * val_ratio))

        test_idx.extend(cls_indices[:n_test])
        val_idx.extend(cls_indices[n_test : n_test + n_val])
        train_idx.extend(cls_indices[n_test + n_val :])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Fit scaler ONLY on training data to prevent data leakage
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-8

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }
