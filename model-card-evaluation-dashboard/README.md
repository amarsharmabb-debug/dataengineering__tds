# Model Card Evaluation Dashboard (Imbalanced Real-World Classification)

## Overview
An end-to-end **Model Card & Interactive Evaluation Dashboard** designed for high-stakes imbalanced classification workflows (such as medical screening, credit card fraud detection, and loan default triage).

Using real-world imbalanced tabular data (**OpenML `mammography` ID 310 — 11,183 instances, 2.32% minority positive rate**, with an automatic offline fallback to an imbalanced 2.5% credit fraud benchmark), this suite trains three distinct classifiers with explicit class-imbalance handling, evaluates them across **Precision, Recall, F1-Score, ROC-AUC, PR-AUC**, and generates:
1. **Interactive Web Dashboard (`outputs/model_card_dashboard.html`)**: A standalone, zero-server interactive HTML dashboard featuring model selector tabs, dynamic decision-threshold slider (`0.10` to `0.90`), live confusion matrix heatmap, overlaid ROC curves, metrics comparison table, and business trade-off analysis.
2. **Static High-Resolution Visuals (`outputs/dashboard_summary.png`)**: Publication-ready PNG summary for reports and presentations.
3. **Structured Model Card JSON (`outputs/model_cards.json`)**: Standardized metadata, intended use, strengths, limitations, and threshold sweeps.

## Project Structure
```text
model-card-evaluation-dashboard/
├── README.md
├── requirements.txt
├── ANALYSIS.md                        # Business & technical justification of model choice under class imbalance
├── src/
│   ├── dataset.py                     # Real imbalanced dataset loader (OpenML Mammography / Credit Fraud fallback)
│   ├── models.py                      # Balanced Logistic Regression, Balanced Random Forest & HistGradientBoosting
│   ├── evaluate.py                    # Confusion matrices, ROC/PR curves, threshold sweeps & Model Card builder
│   ├── dashboard_builder.py           # Generates interactive HTML Model Card Dashboard + static PNG summary
│   └── run_dashboard.py               # Main CLI entry point
└── tests/
    └── test_dashboard.py              # Unit tests for imbalance handling, metrics math & HTML dashboard generation
```

## Quickstart
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the pipeline & generate the interactive dashboard:**
   ```bash
   python src/run_dashboard.py
   ```
3. **Open the interactive dashboard:**
   Double-click **`outputs/model_card_dashboard.html`** in any web browser!
4. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests
   ```
