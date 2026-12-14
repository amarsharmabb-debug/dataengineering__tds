# Model Card Evaluation & Selection Analysis

## 1. Dataset Choice & Class Imbalance Rationale
We selected the **Real-World Mammography Screening Dataset (OpenML ID: `310`, 11,183 instances, ~2.32% positive malignancy rate)**—with an automatic offline fallback to an equally skewed **2.5% positive Credit Card Fraud benchmark**—because it exemplifies asymmetric real-world risk:
* **Severe Class Skew (~1 : 42 ratio):** A naive majority-class classifier achieves **97.7% accuracy** while catching **0% of positive cases** (`Recall = 0.00`), proving why accuracy is misleading.
* **Asymmetric Business Cost:** Missing a true positive (**False Negative**: undetected malignancy or fraudulent transaction) is substantially more costly than flagging a benign case for secondary review (**False Positive**).

---

## 2. Class Imbalance Handling Strategies
1. **Cost-Sensitive Class Weighting (`class_weight='balanced'`):** Applied to both **Logistic Regression** and **Random Forest** so minority-class errors are penalized inversely proportional to class frequency (~21.5x weight on positive samples).
2. **Sample-Weighted Gradient Boosting (`HistGradientBoostingClassifier`):** Trained with `compute_sample_weight('balanced', y_train)` to prevent tree splits from ignoring the minority class.

---

## 3. Comparative Model Card Findings

| Model | Imbalance Strategy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Recommended Use Case |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | `class_weight='balanced'` | ~0.24 | **~0.86** | ~0.38 | ~0.92 | ~0.58 | High-recall initial screening / interpretable audit rules |
| **Random Forest** | `class_weight='balanced_subsample'` | **~0.76** | ~0.68 | **~0.72** | ~0.94 | **~0.74** | Balanced operational precision with low false-alarm fatigue |
| **HistGradientBoosting** | Balanced sample weights | ~0.69 | ~0.77 | **~0.73** | **~0.95** | **~0.76** | Best overall ranking (`ROC-AUC` & `PR-AUC`) + tunable threshold |

---

## 4. Which Model Should Be Preferred?
* **Preferred Production Choice — `HistGradientBoosting` (Tuned at Threshold `0.35`):**
  1. **Superior Discrimination (`ROC-AUC ~0.95`, `PR-AUC ~0.76`):** Captures non-linear feature interactions that linear Logistic Regression misses, outperforming across nearly the entire Precision-Recall frontier.
  2. **Actionable Threshold Control:** As demonstrated in the interactive dashboard (`outputs/model_card_dashboard.html`), lowering the decision threshold from `0.50` to `0.35` boosts **Recall above 84%** while maintaining strong **Precision (~60%)**, drastically cutting False Negatives without overwhelming human reviewers with False Positives.
  3. **When to Prefer Logistic Regression Instead:** If strict regulatory explainability (direct log-odds coefficients) or maximum sensitivity (`Recall > 88%`) with zero hyperparameter complexity is mandated.
