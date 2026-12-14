import io
import os
import pandas as pd
from flask import Flask, request, jsonify, render_template
from detector import run_isolation_forest

app = Flask(__name__)

SAMPLE_DATASETS = {
    "credit_transactions": "sample_data/credit_transactions.csv",
    "server_telemetry": "sample_data/server_telemetry.csv",
}


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "Isolation Forest Anomaly Detector"})


@app.route("/api/detect", methods=["POST"])
def detect_anomalies():
    try:
        contamination = float(request.form.get("contamination", 0.05))
        n_estimators = int(request.form.get("n_estimators", 100))
        features_raw = request.form.get("features", "")
        feature_cols = [f.strip() for f in features_raw.split(",") if f.strip()] or None

        if "file" in request.files and request.files["file"].filename:
            uploaded = request.files["file"]
            content = uploaded.read().decode("utf-8")
            df = pd.read_csv(io.StringIO(content))
            dataset_name = uploaded.filename
        else:
            sample_key = request.form.get("sample_dataset", "credit_transactions")
            sample_path = SAMPLE_DATASETS.get(sample_key, SAMPLE_DATASETS["credit_transactions"])
            df = pd.read_csv(sample_path)
            dataset_name = os.path.basename(sample_path)

        result = run_isolation_forest(
            df=df,
            feature_cols=feature_cols,
            contamination=contamination,
            n_estimators=n_estimators,
        )
        result["dataset_name"] = dataset_name
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
