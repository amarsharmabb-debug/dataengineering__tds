# Interactive Anomaly Detection System Using Isolation Forest

## Overview
A full-stack unsupervised machine learning web application built with **Flask**, **scikit-learn (`IsolationForest`)**, and **Plotly.js**. Users can test built-in datasets or upload any CSV file, tune `contamination` and `n_estimators` via live sliders without page reloads, and inspect detected anomalies on interactive scatter plots and score histograms.

## Local Setup & Quickstart
1. Install dependencies: `pip install -r requirements.txt`
2. Start the Flask server: `python app.py`
3. Open `http://localhost:5000` in your browser.
4. Run unit tests: `python -m unittest discover -s tests`

## Cloud Deployment Steps (Render / Railway / Docker)
1. Push this folder to GitHub.
2. Create a Web Service on Render or Railway pointing to `isolation-forest-anomaly-detector` with start command `gunicorn app:app --bind 0.0.0.0:$PORT`.
3. Or run via Docker: `docker build -t isolation-forest-app . && docker run -p 8000:8000 isolation-forest-app`
