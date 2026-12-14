import argparse
import os
import sys
from typing import List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.corpus import generate_parallel_corpus, tokenize, Vocabulary, PAD_IDX, SOS_IDX
from src.model import Seq2SeqAttentionNMT


class ParallelDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], src_vocab: Vocabulary, trg_vocab: Vocabulary):
        self.data = []
        for en, fr in pairs:
            src_ids = src_vocab.encode(tokenize(en), add_eos=True)
            trg_ids = [SOS_IDX] + trg_vocab.encode(tokenize(fr), add_eos=True)
            self.data.append((torch.tensor(src_ids, dtype=torch.long), torch.tensor(trg_ids, dtype=torch.long)))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]


def collate_pad(batch):
    src_seqs, trg_seqs = zip(*batch)
    src_padded = nn.utils.rnn.pad_sequence(src_seqs, batch_first=True, padding_value=PAD_IDX)
    trg_padded = nn.utils.rnn.pad_sequence(trg_seqs, batch_first=True, padding_value=PAD_IDX)
    return src_padded, trg_padded


def train_model(num_pairs: int = 12500, epochs: int = 12, batch_size: int = 128, lr: float = 2e-3):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NMT Trainer] Generating {num_pairs:,} parallel sentence pairs...")
    pairs = generate_parallel_corpus(num_pairs=num_pairs, seed=42)

    split_idx = int(len(pairs) * 0.90)
    train_pairs, val_pairs = pairs[:split_idx], pairs[split_idx:]

    src_vocab = Vocabulary(min_freq=1)
    trg_vocab = Vocabulary(min_freq=1)
    src_vocab.build([tokenize(en) for en, _ in train_pairs])
    trg_vocab.build([tokenize(fr) for _, fr in train_pairs])
    print(f"[NMT Trainer] Built Vocabularies | Source (EN): {len(src_vocab)} | Target (FR): {len(trg_vocab)}")

    train_loader = DataLoader(ParallelDataset(train_pairs, src_vocab, trg_vocab), batch_size=batch_size, shuffle=True, collate_fn=collate_pad)
    val_loader = DataLoader(ParallelDataset(val_pairs, src_vocab, trg_vocab), batch_size=batch_size, shuffle=False, collate_fn=collate_pad)

    model = Seq2SeqAttentionNMT(
        src_vocab_size=len(src_vocab),
        trg_vocab_size=len(trg_vocab),
        embed_dim=96,
        hidden_dim=128,
        num_heads=4,
        dropout=0.2,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    os.makedirs("artifacts", exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        tf_ratio = max(0.25, 0.75 - 0.04 * epoch)

        for src, trg in train_loader:
            src, trg = src.to(device), trg.to(device)
            optimizer.zero_grad()
            logits, _ = model(src, trg, teacher_forcing_ratio=tf_ratio)
            loss = criterion(logits.reshape(-1, logits.size(-1)), trg[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for src, trg in val_loader:
                src, trg = src.to(device), trg.to(device)
                logits, _ = model(src, trg, teacher_forcing_ratio=0.0)
                loss = criterion(logits.reshape(-1, logits.size(-1)), trg[:, 1:].reshape(-1))
                val_loss += loss.item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

        if avg_val <= best_val_loss:
            best_val_loss = avg_val
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "src_vocab": src_vocab.state_dict(),
                    "trg_vocab": trg_vocab.state_dict(),
                    "config": {"embed_dim": 96, "hidden_dim": 128, "num_heads": 4},
                    "corpus_size": len(pairs),
                },
                "artifacts/nmt_attention_checkpoint.pt",
            )

    print("Saved trained NMT checkpoint -> artifacts/nmt_attention_checkpoint.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multi-Head Attention NMT Model")
    parser.add_argument("--num-pairs", type=int, default=12500, help="Parallel corpus size (>= 10,000)")
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    args = parser.parse_args()
    train_model(num_pairs=args.num_pairs, epochs=args.epochs, batch_size=args.batch_size)
