# Calibrated Probability Scoring Model

## Overview
A complete machine learning pipeline demonstrating **probability calibration** for risk-sensitive binary classification (such as credit default, customer churn, or clinical risk prediction).

Many classifiers—especially tree ensembles (Random Forest, Gradient Boosted Trees) and margin-based models (SVM, Naive Bayes)—rank instances well (high ROC-AUC) but output systematically distorted probabilities (overconfident near extremes or pushed toward 0.5). This project compares multiple model families before and after **Platt Scaling (Sigmoid Calibration)** and **Isotonic Regression**, evaluates calibration rigorously using **Expected Calibration Error (ECE)**, **Brier Score**, and **Log-Loss**, and generates high-resolution **Reliability Diagrams** and **Probability Distribution Shift** charts.

## Project Structure
```text
calibrated-probability-scoring-model/
├── README.md
├── requirements.txt
├── REPORT.md                           # Detailed analysis of findings & decision-threshold impact
├── src/
│   ├── data.py                         # Realistic imbalanced risk-scoring dataset + Train/Calib/Test splits
│   ├── metrics.py                      # Expected Calibration Error (ECE), MCE, Brier Score & Log-Loss
│   ├── models.py                       # Logistic Regression, Random Forest, Gradient Boosting + Platt & Isotonic calibration
│   ├── visualize.py                    # Reliability diagrams, confidence histograms & probability shift plots
│   └── run_pipeline.py                 # End-to-end experiment runner exporting charts & JSON metrics
└── tests/
    └── test_calibration.py             # Unit tests verifying ECE math, calibration improvement & bounds
```

## Quickstart
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the full training, calibration, evaluation & visualization pipeline:**
   ```bash
   python src/run_pipeline.py
   ```
3. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests
   ```
