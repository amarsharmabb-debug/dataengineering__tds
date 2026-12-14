import argparse
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import build_datasets
from src.model import MultiTaskRoadSignCNN
from src.metrics import compute_multitask_metrics


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, occ_loss_weight: float = 1.5):
    model.eval()
    ce_loss_fn = nn.CrossEntropyLoss()
    bce_loss_fn = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    all_sign_preds, all_sign_targets = [], []
    all_occ_probs, all_occ_targets = [], []

    with torch.no_grad():
        for images, sign_labels, occ_labels in loader:
            images = images.to(device)
            sign_labels = sign_labels.to(device)
            occ_labels = occ_labels.to(device)

            sign_logits, occ_logits = model(images)
            loss_cls = ce_loss_fn(sign_logits, sign_labels)
            loss_occ = bce_loss_fn(occ_logits, occ_labels)
            loss = loss_cls + occ_loss_weight * loss_occ
            total_loss += loss.item() * images.size(0)

            all_sign_preds.append(sign_logits.argmax(dim=1).cpu().numpy())
            all_sign_targets.append(sign_labels.cpu().numpy())
            all_occ_probs.append(torch.sigmoid(occ_logits).cpu().numpy())
            all_occ_targets.append(occ_labels.cpu().numpy())

    metrics = compute_multitask_metrics(
        sign_preds=np.concatenate(all_sign_preds),
        sign_targets=np.concatenate(all_sign_targets),
        occ_probs=np.concatenate(all_occ_probs),
        occ_targets=np.concatenate(all_occ_targets),
    )
    metrics["avg_total_loss"] = round(total_loss / len(loader.dataset), 4)
    return metrics


def train_and_evaluate(epochs: int = 15, batch_size: int = 64, lr: float = 1e-3, use_synthetic: bool = False):
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[System] Using device: {device}")

    train_ds, test_ds = build_datasets(data_dir="./data", use_synthetic=use_synthetic, img_size=48)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = MultiTaskRoadSignCNN(num_classes=43, dropout_rate=0.30).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ce_loss_fn = nn.CrossEntropyLoss()
    bce_loss_fn = nn.BCEWithLogitsLoss()
    occ_loss_weight = 1.5  # Higher weight prioritizes safety-critical occlusion recall

    os.makedirs("outputs", exist_ok=True)
    best_f1 = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, sign_labels, occ_labels in train_loader:
            images = images.to(device)
            sign_labels = sign_labels.to(device)
            occ_labels = occ_labels.to(device)

            optimizer.zero_grad()
            sign_logits, occ_logits = model(images)
            loss_cls = ce_loss_fn(sign_logits, sign_labels)
            loss_occ = bce_loss_fn(occ_logits, occ_labels)
            loss = loss_cls + occ_loss_weight * loss_occ
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = round(running_loss / len(train_loader.dataset), 4)
        eval_metrics = evaluate(model, test_loader, device, occ_loss_weight=occ_loss_weight)
        eval_metrics["epoch"] = epoch
        eval_metrics["train_loss"] = train_loss
        history.append(eval_metrics)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | TrainLoss: {train_loss:.4f} | "
            f"SignAcc: {eval_metrics['sign_accuracy_overall']*100:5.2f}% "
            f"(Clear: {eval_metrics['sign_accuracy_clear']*100:5.2f}%, Occ: {eval_metrics['sign_accuracy_occluded']*100:5.2f}%) | "
            f"Occ Precision: {eval_metrics['occlusion_precision']:.4f} | "
            f"Occ Recall: {eval_metrics['occlusion_recall']:.4f} | "
            f"Occ F1: {eval_metrics['occlusion_f1']:.4f}"
        )

        if eval_metrics["occlusion_f1"] >= best_f1:
            best_f1 = eval_metrics["occlusion_f1"]
            torch.save(model.state_dict(), "outputs/best_multitask_road_sign_cnn.pt")

    with open("outputs/evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump({"best_occlusion_f1": best_f1, "epochs": history}, f, indent=2)

    print("\nSaved best checkpoint -> outputs/best_multitask_road_sign_cnn.pt")
    print("Saved metrics report  -> outputs/evaluation_report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train & Evaluate Multi-Task Road Sign Occlusion CNN")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--synthetic", action="store_true", help="Use offline synthetic dataset instead of downloading GTSRB")
    args = parser.parse_args()

    train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, use_synthetic=args.synthetic)
