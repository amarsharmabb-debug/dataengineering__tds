import os
import sys
from pathlib import Path
from typing import List
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.corpus import tokenize, Vocabulary
from src.model import Seq2SeqAttentionNMT
from src.train import train_model

CHECKPOINT_PATH = Path("artifacts/nmt_attention_checkpoint.pt")
WEB_INDEX_PATH = Path("web/index.html")

app = FastAPI(title="Neural Machine Translation Attention Visualizer API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranslateRequest(BaseModel):
    sentence: str


class TranslateResponse(BaseModel):
    source_tokens: List[str]
    target_tokens: List[str]
    translation: str
    num_heads: int
    attention_avg: List[List[float]]         # [trg_len, src_len]
    attention_heads: List[List[List[float]]] # [num_heads, trg_len, src_len]


def load_or_train_model():
    if not CHECKPOINT_PATH.exists():
        print("[API Startup] Checkpoint not found — training 12,500-pair NMT model automatically...")
        train_model(num_pairs=12500, epochs=10, batch_size=128)

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    src_vocab = Vocabulary.from_state_dict(ckpt["src_vocab"])
    trg_vocab = Vocabulary.from_state_dict(ckpt["trg_vocab"])
    cfg = ckpt["config"]

    model = Seq2SeqAttentionNMT(
        src_vocab_size=len(src_vocab),
        trg_vocab_size=len(trg_vocab),
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_heads=cfg["num_heads"],
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, src_vocab, trg_vocab, cfg["num_heads"]


MODEL, SRC_VOCAB, TRG_VOCAB, NUM_HEADS = load_or_train_model()


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return WEB_INDEX_PATH.read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"status": "ok", "num_heads": NUM_HEADS, "src_vocab_size": len(SRC_VOCAB), "trg_vocab_size": len(TRG_VOCAB)}


@app.post("/api/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    raw_tokens = tokenize(req.sentence)
    if not raw_tokens:
        return TranslateResponse(
            source_tokens=[],
            target_tokens=[],
            translation="",
            num_heads=NUM_HEADS,
            attention_avg=[],
            attention_heads=[],
        )

    src_ids = SRC_VOCAB.encode(raw_tokens, add_eos=True)
    source_display_tokens = raw_tokens + ["<eos>"]

    pred_ids, per_step_heads = MODEL.translate_with_attention(src_ids, max_len=25)
    target_tokens = TRG_VOCAB.decode(pred_ids, stop_at_eos=True)

    # Trim per_step_heads to match decoded target_tokens length
    steps = len(target_tokens)
    per_step_heads = per_step_heads[:steps]

    # Build [num_heads, trg_len, src_len] and averaged [trg_len, src_len]
    attention_heads = []
    for h in range(NUM_HEADS):
        head_matrix = [[round(per_step_heads[t][h][s], 4) for s in range(len(source_display_tokens))] for t in range(steps)]
        attention_heads.append(head_matrix)

    attention_avg = [
        [
            round(sum(attention_heads[h][t][s] for h in range(NUM_HEADS)) / NUM_HEADS, 4)
            for s in range(len(source_display_tokens))
        ]
        for t in range(steps)
    ]

    return TranslateResponse(
        source_tokens=source_display_tokens,
        target_tokens=target_tokens,
        translation=" ".join(target_tokens),
        num_heads=NUM_HEADS,
        attention_avg=attention_avg,
        attention_heads=attention_heads,
    )
