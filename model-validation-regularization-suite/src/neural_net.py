import copy
import numpy as np
from typing import List, Dict, Optional, Tuple


class RegularizedMLP:
    """
    Multi-Layer Perceptron (Binary Classification) supporting:
      - He initialization & ReLU hidden layers + Sigmoid output
      - Adam optimizer
      - L2 Weight Decay regularization
      - Inverted Dropout regularization
      - Early Stopping with best-weight restoration
    """

    def __init__(
        self,
        layer_dims: List[int],
        l2_lambda: float = 0.0,
        dropout_rate: float = 0.0,
        learning_rate: float = 0.003,
        seed: int = 42,
    ):
        self.layer_dims = layer_dims
        self.l2_lambda = l2_lambda
        self.dropout_rate = dropout_rate
        self.lr = learning_rate
        self.rng = np.random.default_rng(seed)

        self.params: Dict[str, np.ndarray] = {}
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}
        self.t = 0

        for idx in range(1, len(layer_dims)):
            fan_in = layer_dims[idx - 1]
            fan_out = layer_dims[idx]
            # He initialization
            self.params[f"W{idx}"] = self.rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            self.params[f"b{idx}"] = np.zeros((1, fan_out))

            self.m[f"W{idx}"] = np.zeros_like(self.params[f"W{idx}"])
            self.v[f"W{idx}"] = np.zeros_like(self.params[f"W{idx}"])
            self.m[f"b{idx}"] = np.zeros_like(self.params[f"b{idx}"])
            self.v[f"b{idx}"] = np.zeros_like(self.params[f"b{idx}"])

    @staticmethod
    def _relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def forward(self, X: np.ndarray, training: bool = False) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        cache: Dict[str, np.ndarray] = {"A0": X}
        A = X
        num_layers = len(self.layer_dims) - 1

        for idx in range(1, num_layers):
            Z = A @ self.params[f"W{idx}"] + self.params[f"b{idx}"]
            A = self._relu(Z)
            cache[f"Z{idx}"] = Z

            if training and self.dropout_rate > 0.0:
                keep_prob = 1.0 - self.dropout_rate
                mask = (self.rng.random(A.shape) < keep_prob).astype(np.float64) / keep_prob
                A = A * mask
                cache[f"D{idx}"] = mask

            cache[f"A{idx}"] = A

        Z_out = A @ self.params[f"W{num_layers}"] + self.params[f"b{num_layers}"]
        A_out = self._sigmoid(Z_out)
        cache[f"Z{num_layers}"] = Z_out
        cache[f"A{num_layers}"] = A_out
        return A_out, cache

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray, include_l2: bool = True) -> float:
        m = y_true.shape[0]
        eps = 1e-12
        y_pred_c = np.clip(y_pred, eps, 1.0 - eps)
        y_col = y_true.reshape(-1, 1)

        bce = -np.mean(y_col * np.log(y_pred_c) + (1.0 - y_col) * np.log(1.0 - y_pred_c))
        if include_l2 and self.l2_lambda > 0.0:
            num_layers = len(self.layer_dims) - 1
            l2_sum = sum(np.sum(self.params[f"W{i}"] ** 2) for i in range(1, num_layers + 1))
            bce += (self.l2_lambda / (2.0 * m)) * l2_sum
        return float(bce)

    def backward_and_step(self, y_true: np.ndarray, cache: Dict[str, np.ndarray]) -> None:
        m = y_true.shape[0]
        num_layers = len(self.layer_dims) - 1
        y_col = y_true.reshape(-1, 1)
        grads: Dict[str, np.ndarray] = {}

        dZ = (cache[f"A{num_layers}"] - y_col) / m
        for idx in range(num_layers, 0, -1):
            A_prev = cache[f"A{idx - 1}"]
            grads[f"W{idx}"] = A_prev.T @ dZ + (self.l2_lambda / m) * self.params[f"W{idx}"]
            grads[f"b{idx}"] = np.sum(dZ, axis=0, keepdims=True)

            if idx > 1:
                dA_prev = dZ @ self.params[f"W{idx}"].T
                if f"D{idx - 1}" in cache:
                    dA_prev = dA_prev * cache[f"D{idx - 1}"]
                dZ = dA_prev * (cache[f"Z{idx - 1}"] > 0.0)

        # Adam update
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for key, grad in grads.items():
            self.m[key] = beta1 * self.m[key] + (1.0 - beta1) * grad
            self.v[key] = beta2 * self.v[key] + (1.0 - beta2) * (grad ** 2)
            m_hat = self.m[key] / (1.0 - beta1 ** self.t)
            v_hat = self.v[key] / (1.0 - beta2 ** self.t)
            self.params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(X, training=False)
        return probs.ravel()

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        probs = self.predict_proba(X)
        loss = self.compute_loss(y, probs.reshape(-1, 1), include_l2=False)
        preds = (probs >= 0.5).astype(np.float64)
        acc = float(np.mean(preds == y))
        return {"loss": loss, "accuracy": acc}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 120,
        batch_size: int = 64,
        early_stopping_patience: Optional[int] = None,
    ) -> Dict[str, object]:
        history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "best_epoch": epochs,
            "stopped_early": False,
        }

        best_val_loss = float("inf")
        best_params = copy.deepcopy(self.params)
        best_epoch = 1
        patience_counter = 0
        n_samples = X_train.shape[0]

        for epoch in range(1, epochs + 1):
            perm = self.rng.permutation(n_samples)
            X_shuf, y_shuf = X_train[perm], y_train[perm]

            for start in range(0, n_samples, batch_size):
                xb = X_shuf[start : start + batch_size]
                yb = y_shuf[start : start + batch_size]
                _, cache = self.forward(xb, training=True)
                self.backward_and_step(yb, cache)

            train_metrics = self.evaluate(X_train, y_train)
            val_metrics = self.evaluate(X_val, y_val)

            history["train_loss"].append(train_metrics["loss"])
            history["val_loss"].append(val_metrics["loss"])
            history["train_acc"].append(train_metrics["accuracy"])
            history["val_acc"].append(val_metrics["accuracy"])

            if val_metrics["loss"] < best_val_loss - 1e-4:
                best_val_loss = val_metrics["loss"]
                best_params = copy.deepcopy(self.params)
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            if early_stopping_patience is not None and patience_counter >= early_stopping_patience:
                history["stopped_early"] = True
                history["best_epoch"] = best_epoch
                self.params = best_params
                break

        if early_stopping_patience is not None and not history["stopped_early"]:
            history["best_epoch"] = best_epoch
            self.params = best_params

        return history
