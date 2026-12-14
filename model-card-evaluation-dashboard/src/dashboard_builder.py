import json
import os
from typing import Dict, Any
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HTML_TEMPLATE = '<!DOCTYPE html>\n<html lang="en">\n<head>\n  <meta charset="UTF-8" />\n  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n  <title>Model Card Evaluation Dashboard</title>\n  <style>\n    :root {\n      --bg: #f8fafc;\n      --card: #ffffff;\n      --text: #0f172a;\n      --muted: #475569;\n      --border: #e2e8f0;\n      --primary: #2563eb;\n    }\n    * { box-sizing: border-box; font-family: \'Inter\', -apple-system, BlinkMacSystemFont, sans-serif; }\n    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }\n    .container { max-width: 1220px; margin: 0 auto; }\n    .header { background: #0f172a; color: #f8fafc; padding: 24px 28px; border-radius: 14px; margin-bottom: 22px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }\n    .header h1 { margin: 0; font-size: 1.55rem; }\n    .header p { margin: 6px 0 0; color: #94a3b8; font-size: 0.92rem; }\n    .pill { background: rgba(56, 189, 248, 0.18); color: #38bdf8; padding: 6px 14px; border-radius: 999px; font-weight: 600; font-size: 0.85rem; }\n    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }\n    @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }\n    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); margin-bottom: 20px; }\n    .card h2 { margin: 0 0 14px; font-size: 1.12rem; border-bottom: 1px solid var(--border); padding-bottom: 10px; }\n    .tabs { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }\n    .tab-btn { border: 1px solid var(--border); background: #f1f5f9; color: var(--text); padding: 9px 16px; border-radius: 8px; font-weight: 600; cursor: pointer; }\n    .tab-btn.active { background: var(--primary); color: #fff; border-color: var(--primary); }\n    .slider-box { background: #f1f5f9; padding: 14px 18px; border-radius: 10px; margin-bottom: 18px; display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }\n    .slider-box input[type="range"] { flex: 1; min-width: 200px; }\n    .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }\n    .kpi { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 12px; text-align: center; }\n    .kpi .val { font-size: 1.35rem; font-weight: 700; color: var(--primary); }\n    .kpi .lbl { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; margin-top: 4px; }\n    table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }\n    th, td { padding: 11px 12px; border-bottom: 1px solid var(--border); text-align: left; }\n    th { background: #f8fafc; font-weight: 700; color: var(--muted); }\n    .cm-table { width: 100%; max-width: 440px; margin: 12px auto; text-align: center; }\n    .cm-table td.cell { width: 140px; height: 84px; border: 2px solid #fff; border-radius: 8px; font-weight: 700; font-size: 1.05rem; }\n    .meta-box { background: #f8fafc; border-left: 4px solid var(--primary); padding: 12px 16px; border-radius: 6px; font-size: 0.9rem; line-height: 1.5; }\n    .rec-banner { background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 12px; padding: 20px; line-height: 1.6; }\n  </style>\n</head>\n<body>\n  <div class="container">\n    <div class="header">\n      <div>\n        <h1>Model Card Evaluation Dashboard</h1>\n        <p id="datasetSubtitle"></p>\n      </div>\n      <div class="pill" id="imbalanceBadge"></div>\n    </div>\n\n    <div class="card">\n      <h2>1. Model Comparison Table (Live at Selected Decision Threshold)</h2>\n      <div class="slider-box">\n        <label for="thresholdSlider"><strong>Decision Probability Threshold:</strong></label>\n        <input type="range" id="thresholdSlider" min="0.10" max="0.90" step="0.05" value="0.50" oninput="updateDashboard()" />\n        <span style="font-size:1.1rem;font-weight:700;color:var(--primary);" id="thresholdDisplay">0.50</span>\n      </div>\n      <table>\n        <thead>\n          <tr>\n            <th>Model Name</th>\n            <th>Imbalance Handling Strategy</th>\n            <th>Precision</th>\n            <th>Recall (Sensitivity)</th>\n            <th>F1-Score</th>\n            <th>ROC-AUC</th>\n            <th>PR-AUC</th>\n          </tr>\n        </thead>\n        <tbody id="comparisonTableBody"></tbody>\n      </table>\n    </div>\n\n    <div class="grid-2">\n      <div class="card">\n        <h2>2. Interactive Confusion Matrix & Model Card</h2>\n        <div class="tabs" id="modelTabs"></div>\n        <div class="kpi-row" id="kpiRow"></div>\n        <table class="cm-table" id="confusionMatrixTable"></table>\n        <div class="meta-box" id="modelCardNotes"></div>\n      </div>\n\n      <div class="card">\n        <h2>3. ROC Curves Comparison (All Models)</h2>\n        <svg id="rocSvg" viewBox="0 0 460 360" style="width:100%;height:auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;"></svg>\n        <div id="rocLegend" style="display:flex;gap:16px;flex-wrap:wrap;justify-content:center;margin-top:12px;font-size:0.88rem;"></div>\n      </div>\n    </div>\n\n    <div class="card rec-banner">\n      <h2 style="border-bottom-color:#bfdbfe;color:#1e3a8a;">4. Decision Justification & Model Selection Recommendation</h2>\n      <p style="margin:0;">\n        <strong>Why Accuracy Fails Here:</strong> Because positive events represent only <span id="posRateText"></span> of the dataset, predicting "Negative" for every case yields >97% accuracy while missing 100% of true positive risks.<br/><br/>\n        <strong>Recommended Production Model — Cost-Sensitive HistGradientBoosting:</strong>\n        HistGradientBoosting achieves the highest threshold-independent discrimination (<strong>ROC-AUC</strong> and <strong>PR-AUC</strong>) across the operating curve. By lowering the decision threshold on the slider above from <code>0.50</code> to <code>0.35</code>, stakeholders significantly increase <strong>Recall</strong> (catching more high-risk positive events) while keeping <strong>False Positives</strong> well below linear Logistic Regression—striking the optimal business balance between safety/fraud capture and manual review cost.\n      </p>\n    </div>\n  </div>\n\n  <script>\n    const DATA = __PAYLOAD_JSON__;\n    const MODEL_KEYS = Object.keys(DATA.cards);\n    const COLORS = {\n      logistic_regression: \'#2563eb\',\n      random_forest: \'#16a34a\',\n      hist_gradient_boosting: \'#dc2626\'\n    };\n    let selectedModel = MODEL_KEYS[2] || MODEL_KEYS[0];\n\n    function init() {\n      const ds = DATA.dataset;\n      document.getElementById(\'datasetSubtitle\').textContent =\n        `${ds.name} | Total Samples: ${ds.total_samples.toLocaleString()} (Test Set: ${ds.test_samples.toLocaleString()})`;\n      document.getElementById(\'imbalanceBadge\').textContent =\n        `Class Imbalance Ratio ${ds.imbalance_ratio} (${ds.positive_rate_pct}% Positive)`;\n      document.getElementById(\'posRateText\').textContent = `${ds.positive_rate_pct}%`;\n\n      const tabsEl = document.getElementById(\'modelTabs\');\n      MODEL_KEYS.forEach(k => {\n        const btn = document.createElement(\'button\');\n        btn.className = \'tab-btn\' + (k === selectedModel ? \' active\' : \'\');\n        btn.textContent = DATA.cards[k].short_name;\n        btn.onclick = () => {\n          selectedModel = k;\n          document.querySelectorAll(\'.tab-btn\').forEach(b => b.classList.remove(\'active\'));\n          btn.classList.add(\'active\');\n          updateDashboard();\n        };\n        tabsEl.appendChild(btn);\n      });\n\n      renderRocSvg();\n      updateDashboard();\n    }\n\n    function getMetricsAtThreshold(card, thresh) {\n      let best = card.threshold_sweep[0];\n      let minDiff = Math.abs(best.threshold - thresh);\n      for (const item of card.threshold_sweep) {\n        const d = Math.abs(item.threshold - thresh);\n        if (d < minDiff) {\n          minDiff = d;\n          best = item;\n        }\n      }\n      return best;\n    }\n\n    function updateDashboard() {\n      const thresh = parseFloat(document.getElementById(\'thresholdSlider\').value);\n      document.getElementById(\'thresholdDisplay\').textContent = thresh.toFixed(2);\n\n      const tbody = document.getElementById(\'comparisonTableBody\');\n      tbody.innerHTML = \'\';\n      MODEL_KEYS.forEach(k => {\n        const card = DATA.cards[k];\n        const m = getMetricsAtThreshold(card, thresh);\n        const tr = document.createElement(\'tr\');\n        if (k === selectedModel) tr.style.background = \'#eff6ff\';\n        tr.innerHTML = `\n          <td><strong>${card.model_name}</strong></td>\n          <td style="color:#475569;font-size:0.84rem;">${card.imbalance_strategy}</td>\n          <td>${(m.precision * 100).toFixed(1)}%</td>\n          <td>${(m.recall * 100).toFixed(1)}%</td>\n          <td><strong>${(m.f1_score * 100).toFixed(1)}%</strong></td>\n          <td>${card.roc_auc.toFixed(4)}</td>\n          <td>${card.pr_auc.toFixed(4)}</td>\n        `;\n        tbody.appendChild(tr);\n      });\n\n      const activeCard = DATA.cards[selectedModel];\n      const am = getMetricsAtThreshold(activeCard, thresh);\n      document.getElementById(\'kpiRow\').innerHTML = `\n        <div class="kpi"><div class="val">${(am.precision * 100).toFixed(1)}%</div><div class="lbl">Precision</div></div>\n        <div class="kpi"><div class="val">${(am.recall * 100).toFixed(1)}%</div><div class="lbl">Recall</div></div>\n        <div class="kpi"><div class="val">${(am.f1_score * 100).toFixed(1)}%</div><div class="lbl">F1-Score</div></div>\n        <div class="kpi"><div class="val">${activeCard.roc_auc.toFixed(3)}</div><div class="lbl">ROC-AUC</div></div>\n      `;\n\n      const cm = am.confusion_matrix;\n      const maxVal = Math.max(cm.tn, cm.fp, cm.fn, cm.tp, 1);\n      const cellBg = (val, rgb) => `rgba(${rgb}, ${0.15 + 0.75 * (val / maxVal)})`;\n      const txtCol = (val) => (val / maxVal > 0.55 ? \'#ffffff\' : \'#0f172a\');\n\n      document.getElementById(\'confusionMatrixTable\').innerHTML = `\n        <tr><th></th><th>Predicted: Negative (0)</th><th>Predicted: Positive (1)</th></tr>\n        <tr>\n          <th>Actual: Negative (0)</th>\n          <td class="cell" style="background:${cellBg(cm.tn, \'37, 99, 235\')};color:${txtCol(cm.tn)};">True Neg (TN)<br/>${cm.tn.toLocaleString()}</td>\n          <td class="cell" style="background:${cellBg(cm.fp, \'217, 119, 6\')};color:${txtCol(cm.fp)};">False Pos (FP)<br/>${cm.fp.toLocaleString()}</td>\n        </tr>\n        <tr>\n          <th>Actual: Positive (1)</th>\n          <td class="cell" style="background:${cellBg(cm.fn, \'220, 38, 38\')};color:${txtCol(cm.fn)};">False Neg (FN)<br/>${cm.fn.toLocaleString()}</td>\n          <td class="cell" style="background:${cellBg(cm.tp, \'22, 163, 74\')};color:${txtCol(cm.tp)};">True Pos (TP)<br/>${cm.tp.toLocaleString()}</td>\n        </tr>\n      `;\n\n      const notes = activeCard.model_card_notes;\n      document.getElementById(\'modelCardNotes\').innerHTML = `\n        <strong>Intended Use:</strong> ${notes.intended_use}<br/>\n        <strong>Strengths:</strong> ${notes.strengths}<br/>\n        <strong>Limitations:</strong> ${notes.limitations}\n      `;\n    }\n\n    function renderRocSvg() {\n      const svg = document.getElementById(\'rocSvg\');\n      const padL = 50, padB = 40, padT = 20, padR = 20;\n      const w = 460 - padL - padR;\n      const h = 360 - padT - padB;\n      const toX = fpr => padL + fpr * w;\n      const toY = tpr => padT + (1 - tpr) * h;\n\n      let out = `\n        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + h}" stroke="#94a3b8" stroke-width="1.5"/>\n        <line x1="${padL}" y1="${padT + h}" x2="${padL + w}" y2="${padT + h}" stroke="#94a3b8" stroke-width="1.5"/>\n        <line x1="${toX(0)}" y1="${toY(0)}" x2="${toX(1)}" y2="${toY(1)}" stroke="#cbd5e1" stroke-dasharray="5,5" stroke-width="1.5"/>\n        <text x="${padL + w/2}" y="350" text-anchor="middle" font-size="12" fill="#475569">False Positive Rate (1 - Specificity)</text>\n        <text x="16" y="${padT + h/2}" text-anchor="middle" font-size="12" fill="#475569" transform="rotate(-90, 16, ${padT + h/2})">True Positive Rate (Recall)</text>\n      `;\n\n      const legendEl = document.getElementById(\'rocLegend\');\n      legendEl.innerHTML = \'\';\n\n      MODEL_KEYS.forEach(k => {\n        const card = DATA.cards[k];\n        const col = COLORS[k];\n        const pts = card.roc_curve.fpr.map((f, idx) => `${toX(f).toFixed(1)},${toY(card.roc_curve.tpr[idx]).toFixed(1)}`).join(\' \');\n        out += `<polyline fill="none" stroke="${col}" stroke-width="2.8" points="${pts}"/>`;\n        legendEl.innerHTML += `<span><strong style="color:${col};">&#9632;</strong> ${card.short_name} (AUC=${card.roc_auc.toFixed(3)})</span>`;\n      });\n\n      svg.innerHTML = out;\n    }\n\n    window.addEventListener(\'DOMContentLoaded\', init);\n  </script>\n</body>\n</html>\n'


def save_static_dashboard_png(
    cards: Dict[str, Dict[str, Any]],
    dataset_meta: Dict[str, Any],
    output_path: str = "outputs/dashboard_summary.png",
) -> str:
    """
    Renders a 2x3 static visual summary (ROC Curves, PR Curves, Metrics Bar Chart, and 3 Confusion Matrix Heatmaps).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=150)

    colors = {
        "logistic_regression": "#1f77b4",
        "random_forest": "#2ca02c",
        "hist_gradient_boosting": "#d62728",
    }

    # 1. ROC Curves
    ax_roc = axes[0, 0]
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (AUC=0.50)")
    for key, card in cards.items():
        ax_roc.plot(
            card["roc_curve"]["fpr"],
            card["roc_curve"]["tpr"],
            color=colors[key],
            linewidth=2.2,
            label=f"{card['short_name']} (AUC={card['roc_auc']:.3f})",
        )
    ax_roc.set_title("ROC Curves Comparison", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.grid(True, alpha=0.3)
    ax_roc.legend(loc="lower right", fontsize=8.5)

    # 2. Precision-Recall Curves
    ax_pr = axes[0, 1]
    baseline_pr = dataset_meta["positive_rate_pct"] / 100.0
    ax_pr.axhline(baseline_pr, color="gray", linestyle="--", alpha=0.6, label=f"Baseline ({baseline_pr:.3f})")
    for key, card in cards.items():
        ax_pr.plot(
            card["pr_curve"]["recall"],
            card["pr_curve"]["precision"],
            color=colors[key],
            linewidth=2.2,
            label=f"{card['short_name']} (PR-AUC={card['pr_auc']:.3f})",
        )
    ax_pr.set_title("Precision-Recall Curves (Imbalance Focus)", fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.grid(True, alpha=0.3)
    ax_pr.legend(loc="upper right", fontsize=8.5)

    # 3. Grouped Metrics Bar Chart (@ Threshold = 0.50)
    ax_bar = axes[0, 2]
    keys = list(cards.keys())
    short_names = [cards[k]["short_name"] for k in keys]
    metric_names = ["precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(short_names))
    w = 0.18

    for idx, (m_key, m_lbl) in enumerate(zip(metric_names, metric_labels)):
        vals = [
            cards[k]["roc_auc"] if m_key == "roc_auc" else cards[k]["default_metrics"][m_key]
            for k in keys
        ]
        ax_bar.bar(x + (idx - 1.5) * w, vals, width=w, label=m_lbl)

    ax_bar.set_title("Metrics Comparison (Threshold = 0.50)", fontweight="bold")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(short_names, fontsize=9)
    ax_bar.set_ylim(0, 1.12)
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.legend(loc="upper right", fontsize=8)

    # 4-6. Confusion Matrix Heatmaps (Bottom Row)
    for col_idx, key in enumerate(keys):
        ax_cm = axes[1, col_idx]
        cm_dict = cards[key]["default_metrics"]["confusion_matrix"]
        mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        im = ax_cm.imshow(mat, cmap="Blues")
        ax_cm.set_title(f"{cards[key]['short_name']}\nConfusion Matrix (t=0.50)", fontweight="bold", fontsize=10.5)
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred: Neg (0)", "Pred: Pos (1)"])
        ax_cm.set_yticklabels(["Actual: Neg (0)", "Actual: Pos (1)"])

        cell_tags = [["TN", "FP"], ["FN", "TP"]]
        for r in range(2):
            for c in range(2):
                val = mat[r, c]
                text_col = "white" if val > mat.max() * 0.5 else "black"
                ax_cm.text(c, r, f"{cell_tags[r][c]}\n{val:,}", ha="center", va="center", color=text_col, fontweight="bold")
        fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    plt.suptitle(
        f"Model Card Evaluation Dashboard — {dataset_meta['name']} (Positive Rate: {dataset_meta['positive_rate_pct']}%)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path)
    plt.close(fig)
    return output_path


def build_interactive_html_dashboard(
    cards: Dict[str, Dict[str, Any]],
    dataset_meta: Dict[str, Any],
    output_path: str = "outputs/model_card_dashboard.html",
) -> str:
    """
    Generates a self-contained interactive HTML5 + SVG + JS Model Card Evaluation Dashboard.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    payload_json = json.dumps({"dataset": dataset_meta, "cards": cards})
    rendered_html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(rendered_html)
    return output_path
