# Custom Multi-Task CNN for Road Sign Classification & Occlusion Detection

## Overview
A PyTorch multi-task Convolutional Neural Network (CNN) designed for autonomous vehicle perception systems. Instead of only predicting a traffic sign class, the model features a **dual output head**:
1. **Traffic Sign Classification Head (`43` GTSRB classes)** — Cross-Entropy Loss.
2. **Binary Occlusion Detection Head (`0 = Clear`, `1 = Occluded`)** — Binary Cross-Entropy with Logits Loss (`BCEWithLogitsLoss`).

When an autonomous perception stack detects high occlusion probability, it can trigger safety fallbacks (e.g., sensor fusion handoff, speed reduction, or driver alert) rather than trusting an uncertain classification.

## Project Structure
```text
road-sign-occlusion-cnn/
├── README.md
├── requirements.txt
├── src/
│   ├── augmentations.py       # Realistic synthetic occluders (leaves, mud splatter, spray-paint graffiti)
│   ├── dataset.py             # GTSRB loader with automatic fallback synthetic sign generator for offline testing
│   ├── model.py               # Custom Residual-SE Multi-Task CNN with dual classification & occlusion heads
│   ├── metrics.py             # Safety-critical evaluation (Occlusion Precision, Recall, F1, ROC-AUC, PR-AUC)
│   └── train_eval.py          # End-to-end training loop, validation checkpointing & test evaluation
└── tests/
    └── test_pipeline.py       # Unit tests for occlusion augmentation, dual-head shapes & metric computation
```

## Quickstart
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train & evaluate (automatically uses `torchvision.datasets.GTSRB` if available, or runs seamlessly in synthetic offline mode via `--synthetic`):**
   ```bash
   python src/train_eval.py --epochs 15 --batch-size 64
   ```
   *(For an instant offline smoke test without downloading GTSRB:)*
   ```bash
   python src/train_eval.py --synthetic --epochs 5
   ```
3. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests
   ```
