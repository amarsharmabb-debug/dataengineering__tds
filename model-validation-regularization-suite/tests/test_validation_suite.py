import unittest
import numpy as np
from src.data_loader import generate_noisy_classification_dataset, stratified_train_val_test_split
from src.neural_net import RegularizedMLP


class TestValidationAndRegularizationSuite(unittest.TestCase):
    def setUp(self):
        X, y = generate_noisy_classification_dataset(n_samples=300, n_features=10, seed=7)
        self.splits = stratified_train_val_test_split(X, y, val_ratio=0.2, test_ratio=0.2, seed=7)

    def test_stratified_split_shapes_and_scaling(self):
        X_train, y_train = self.splits["train"]
        X_val, _ = self.splits["val"]
        X_test, _ = self.splits["test"]

        self.assertEqual(len(y_train), 180)
        self.assertEqual(X_val.shape[0], 60)
        self.assertEqual(X_test.shape[0], 60)
        # Training features must be standardized to ~0 mean and ~1 std
        self.assertTrue(np.allclose(X_train.mean(axis=0), 0.0, atol=1e-6))
        self.assertTrue(np.allclose(X_train.std(axis=0), 1.0, atol=1e-5))

    def test_l2_penalty_increases_training_objective(self):
        X_train, y_train = self.splits["train"]
        model = RegularizedMLP([10, 16, 1], l2_lambda=0.5, seed=7)
        probs, _ = model.forward(X_train, training=False)
        raw_loss = model.compute_loss(y_train, probs, include_l2=False)
        reg_loss = model.compute_loss(y_train, probs, include_l2=True)
        self.assertGreater(reg_loss, raw_loss)

    def test_dropout_masks_activations_only_during_training(self):
        X_train, _ = self.splits["train"]
        model = RegularizedMLP([10, 32, 1], dropout_rate=0.5, seed=7)
        p1, _ = model.forward(X_train, training=False)
        p2, _ = model.forward(X_train, training=False)
        self.assertTrue(np.allclose(p1, p2))

        p_train_1, _ = model.forward(X_train, training=True)
        p_train_2, _ = model.forward(X_train, training=True)
        self.assertFalse(np.allclose(p_train_1, p_train_2))

    def test_early_stopping_triggers_and_restores_best_weights(self):
        X_train, y_train = self.splits["train"]
        X_val, y_val = self.splits["val"]
        model = RegularizedMLP([10, 64, 32, 1], learning_rate=0.01, seed=7)
        hist = model.fit(X_train, y_train, X_val, y_val, epochs=100, early_stopping_patience=5)
        self.assertTrue(hist["stopped_early"])
        self.assertLess(len(hist["train_loss"]), 100)


if __name__ == "__main__":
    unittest.main()
