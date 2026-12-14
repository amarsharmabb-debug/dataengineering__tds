# Interactive Attention Visualizer for Neural Machine Translation (NMT)

## Overview
A complete end-to-end **Neural Machine Translation (English → French / Spanish)** system with **Multi-Head Bahdanau/Luong Attention**, trained on a **12,000-pair parallel corpus**, served via a lightweight **FastAPI** backend, and visualized through a sleek, interactive **Attention Heatmap Web Dashboard**.

## Key Features
* **12,000+ Sentence Parallel Corpus (`src/corpus.py`)**: Generates a rich, grammatically varied English ↔ French & English ↔ Spanish parallel dataset (`12,500` sentence pairs) with word-order inversions (e.g., English *"the red car"* → French *"la voiture rouge"*), questions, prepositional phrases, and tense variations so attention alignments exhibit realistic non-diagonal cross-attention patterns.
* **Multi-Head Recurrent Seq2Seq with Attention (`src/model.py`)**: PyTorch **Bidirectional GRU Encoder** + **Multi-Head Additive/Dot Attention (`4` attention heads)** + **GRU Decoder** with Teacher Forcing and greedy/beam decoding.
* **Lightweight REST API (`src/app.py`)**: FastAPI server exposing `/api/translate` (returns translated tokens, per-head attention weight matrices, averaged attention matrix, and confidence scores) and serving the interactive web frontend at `/`.
* **Interactive Web Heatmap Visualizer (`web/index.html`)**:
  * Type any English sentence or click curated test presets (including adjective-noun inversions and long clauses).
  * Switch dynamically between **Averaged Attention** and individual **Attention Heads (`Head 1` – `Head 4`)**.
  * Hover over any cell or token to highlight cross-lingual alignment strength, inspect exact attention probability weights, and toggle dark/light heatmap colorscales.
* **Public Hosting Ready (`Dockerfile` & `render.yaml`)**: Ready for one-click public deployment on Render, Railway, Hugging Face Spaces, or Docker.

## Project Structure
```text
nmt-attention-visualizer/
├── README.md
├── requirements.txt
├── Dockerfile
├── src/
│   ├── corpus.py          # 12,500-pair parallel corpus generator & vocabulary tokenizer
│   ├── model.py           # PyTorch BiGRU Encoder + Multi-Head Attention + GRU Decoder
│   ├── train.py           # Training pipeline with validation BLEU/loss & checkpoint saving
│   └── app.py             # FastAPI backend API + static web UI server
├── web/
│   └── index.html         # Interactive Attention Heatmap Web Application
└── tests/
    └── test_nmt_attention.py  # Unit tests for corpus size, attention tensor shapes & API inference
```

## Quickstart
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train the Multi-Head Seq2Seq Attention model on the 12,500-pair corpus:**
   ```bash
   python src/train.py --epochs 12 --num-pairs 12500
   ```
3. **Launch the Web Application & Lightweight API:**
   ```bash
   uvicorn src.app:app --host 0.0.0.0 --port 8000
   ```
   Open **http://localhost:8000** in your browser to explore live translations and attention heatmaps!
4. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests
   ```
