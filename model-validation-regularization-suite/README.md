# Robust Model Validation Suite with Regularization Experiments

## Overview
A complete, reproducible neural network validation and regularization experimentation suite built in Python. It systematically diagnoses overfitting on a noisy tabular binary classification dataset by comparing four model configurations across **Train / Validation / Test** splits:

1. **Baseline MLP (`baseline`)**: Unregularized 3-layer Multi-Layer Perceptron (`[128, 64, 32]`) trained for 120 epochs—deliberately over-parameterized to demonstrate memorization and validation loss divergence.
2. **L2 Weight Decay (`l2_regularized`)**: Penalizes large weights via L2 regularization (`alpha = 0.05`) to constrain model capacity and smooth decision boundaries.
3. **Dropout Regularization (`dropout_regularized`)**: Applies inverted Dropout (`p = 0.35`) during forward passes to prevent neuron co-adaptation.
4. **Combined Regularization + Early Stopping (`l2_dropout_early_stopping`)**: Combines L2 weight decay (`alpha = 0.02`), Dropout (`p = 0.25`), and **Early Stopping** (`patience = 12`, restoring best validation weights).

## Project Structure
```text
model-validation-regularization-suite/
├── README.md
├── requirements.txt
├── REPORT.md                         # Engineering summary of validation curves, test metrics & recommendations
├── src/
│   ├── data_loader.py                # Synthetic noisy dataset generator, standardization & 60/20/20 stratified split
│   ├── neural_net.py                 # Modular NumPy MLP with forward/backprop, L2 penalty, Dropout & Early Stopping
│   ├── experiments.py                # End-to-end experiment runner, hyperparameter sweep & test set evaluator
│   └── plotting.py                   # Learning curve & generalization gap plotter (saves PNG charts)
├── outputs/                          # Generated learning curve plots & metrics JSON (populated on run)
└── tests/
    └── test_validation_suite.py      # Unit tests for data leakage prevention, L2 loss, dropout & early stopping
```

## Quickstart
1. **Install dependencies** (only `numpy` and `matplotlib` are required):
   ```bash
   pip install -r requirements.txt
   ```
2. **Run all regularization experiments, generate plots, and evaluate on the test set:**
   ```bash
   python src/experiments.py
   ```
3. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests
   ```
