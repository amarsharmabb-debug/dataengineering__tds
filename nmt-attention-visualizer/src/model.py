from typing import Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.corpus import PAD_IDX, SOS_IDX, EOS_IDX


class BidirectionalEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.gru(embedded)  # outputs: [B, S, 2*H]
        # Combine forward and backward final hidden states
        cat_hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        dec_init_hidden = torch.tanh(self.fc_hidden(cat_hidden)).unsqueeze(0)  # [1, B, H]
        return outputs, dec_init_hidden


class MultiHeadBahdanauAttention(nn.Module):
    """
    Multi-Head Additive (Bahdanau) Attention mechanism.
    Computes independent attention distributions across `num_heads` heads so users can
    inspect specialized alignments (e.g. syntactic reordering vs. lexical matching).
    """

    def __init__(self, enc_dim: int, dec_dim: int, num_heads: int = 4):
        super().__init__()
        assert dec_dim % num_heads == 0, "dec_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dec_dim // num_heads

        self.W_query = nn.Linear(dec_dim, dec_dim, bias=False)
        self.W_key = nn.Linear(enc_dim, dec_dim, bias=False)
        self.v_score = nn.Parameter(torch.randn(num_heads, self.head_dim) * 0.1)

    def forward(
        self,
        dec_hidden: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # dec_hidden: [B, H], enc_outputs: [B, S, 2*H], src_mask: [B, S]
        B, S, _ = enc_outputs.size()

        q = self.W_query(dec_hidden).view(B, 1, self.num_heads, self.head_dim)   # [B, 1, Heads, D]
        k = self.W_key(enc_outputs).view(B, S, self.num_heads, self.head_dim)   # [B, S, Heads, D]

        energy = torch.tanh(q + k)                                              # [B, S, Heads, D]
        scores = torch.einsum("bshd,hd->bhs", energy, self.v_score)             # [B, Heads, S]

        # Mask out <pad> tokens
        mask_expanded = src_mask.unsqueeze(1).expand(-1, self.num_heads, -1)
        scores = scores.masked_fill(~mask_expanded, -1e9)

        head_weights = F.softmax(scores, dim=-1)                                # [B, Heads, S]
        avg_weights = head_weights.mean(dim=1)                                  # [B, S]
        context = torch.bmm(avg_weights.unsqueeze(1), enc_outputs).squeeze(1)   # [B, 2*H]
        return context, head_weights


class AttentionDecoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        enc_dim = hidden_dim * 2
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.attention = MultiHeadBahdanauAttention(enc_dim=enc_dim, dec_dim=hidden_dim, num_heads=num_heads)
        self.gru = nn.GRU(embed_dim + enc_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim + enc_dim + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward_step(
        self,
        input_token: torch.Tensor,
        hidden: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(input_token)).unsqueeze(1)  # [B, 1, E]
        context, head_weights = self.attention(hidden.squeeze(0), enc_outputs, src_mask)
        context_unsq = context.unsqueeze(1)                                # [B, 1, 2*H]

        rnn_input = torch.cat((embedded, context_unsq), dim=2)
        output, hidden = self.gru(rnn_input, hidden)

        pred_input = torch.cat((output.squeeze(1), context, embedded.squeeze(1)), dim=1)
        logits = self.fc_out(pred_input)
        return logits, hidden, head_weights


class Seq2SeqAttentionNMT(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        trg_vocab_size: int,
        embed_dim: int = 96,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.encoder = BidirectionalEncoder(src_vocab_size, embed_dim, hidden_dim, dropout)
        self.decoder = AttentionDecoder(trg_vocab_size, embed_dim, hidden_dim, num_heads, dropout)

    def forward(
        self,
        src: torch.Tensor,
        trg: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, trg_len = trg.size()
        trg_vocab_size = self.decoder.fc_out.out_features
        src_mask = src != PAD_IDX

        enc_outputs, hidden = self.encoder(src)
        outputs = torch.zeros(B, trg_len - 1, trg_vocab_size, device=src.device)
        all_head_weights = []

        input_tok = trg[:, 0]  # <sos>
        for t in range(1, trg_len):
            logits, hidden, head_weights = self.decoder.forward_step(input_tok, hidden, enc_outputs, src_mask)
            outputs[:, t - 1] = logits
            all_head_weights.append(head_weights)

            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = logits.argmax(dim=1)
            input_tok = trg[:, t] if teacher_force else top1

        # attn_tensor: [B, trg_len-1, num_heads, src_len]
        attn_tensor = torch.stack(all_head_weights, dim=1)
        return outputs, attn_tensor

    @torch.no_grad()
    def translate_with_attention(self, src_ids: List[int], max_len: int = 25):
        self.eval()
        device = next(self.parameters()).device
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
        src_mask = src_tensor != PAD_IDX

        enc_outputs, hidden = self.encoder(src_tensor)
        input_tok = torch.tensor([SOS_IDX], dtype=torch.long, device=device)

        pred_ids = []
        per_step_heads = []  # each entry: [num_heads, src_len]

        for _ in range(max_len):
            logits, hidden, head_weights = self.decoder.forward_step(input_tok, hidden, enc_outputs, src_mask)
            next_id = int(logits.argmax(dim=1).item())
            if next_id == EOS_IDX:
                break
            pred_ids.append(next_id)
            per_step_heads.append(head_weights.squeeze(0).cpu().tolist())
            input_tok = torch.tensor([next_id], dtype=torch.long, device=device)

        return pred_ids, per_step_heads
