"""
Text -> word2vec embeddings -> N RoPE transformer layers -> masked mean pool -> MLP -> 2 outputs.

Requirements:  use uv sync --group dl

AI-generated
"""
import math
import re
import random
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


import pandas as pd

PAD, UNK = 0, 1


# --------------------------------------------------------------------------- #
# Tokenisation + word2vec embedding matrix
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9']+", text)


def load_word2vec(texts: Optional[List[str]] = None, pretrained: bool = True, dim: int = 100):
    """
    pretrained=True  -> Google News 300d vectors via gensim downloader (~1.6GB download, cached).
    pretrained=False -> train a small word2vec on `texts` (handy for quick tests).
    Returns a gensim KeyedVectors object.
    """
    if pretrained:
        import gensim.downloader as api
        return api.load("word2vec-google-news-300")
    from gensim.models import Word2Vec
    sentences = [[t.lower() for t in tokenize(x)] for x in texts]
    return Word2Vec(sentences, vector_size=dim, window=5, min_count=1, workers=4, epochs=20).wv


def build_vocab_and_matrix(texts: List[str], kv):
    """Vocab over the dataset; embedding rows come from word2vec (random small init if OOV)."""
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for t in texts:
        for w in tokenize(t):
            if w not in vocab:
                vocab[w] = len(vocab)

    dim = kv.vector_size
    mat = np.random.normal(0, 0.1, (len(vocab), dim)).astype(np.float32)
    mat[PAD] = 0.0
    hits = 0
    for w, i in vocab.items():
        if i < 2:
            continue
        for cand in (w, w.lower()):  # GoogleNews is case-sensitive
            if cand in kv:
                mat[i] = kv[cand]
                hits += 1
                break
    print(f"word2vec coverage: {hits}/{len(vocab) - 2} words")
    return vocab, torch.from_numpy(mat)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class TextRegressionDataset(Dataset):
    def __init__(self, texts: List[str], targets: np.ndarray, vocab: dict, max_len: int = 128):
        self.vocab, self.max_len = vocab, max_len
        self.texts = list(texts)
        self.targets = torch.as_tensor(np.asarray(targets, dtype=np.float32))

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        ids = [self.vocab.get(w, UNK) for w in tokenize(self.texts[i])][: self.max_len]
        if not ids:  # guarantee at least one valid token
            ids = [UNK]
        return torch.tensor(ids), self.targets[i]


def collate(batch):
    seqs, ys = zip(*batch)
    ids = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=PAD)
    return ids, (ids != PAD), torch.stack(ys)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 2048, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(max_len).float(), inv_freq)  # (T, D/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (T, D)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q, k):  # q, k: (B, H, T, D)
        T = q.size(2)
        cos, sin = self.cos[:T][None, None], self.sin[:T][None, None]
        return (q * cos + self._rotate_half(q) * sin,
                k * cos + self._rotate_half(k) * sin)


class RoPEAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, max_len: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.dh, max_len)
        self.dropout = dropout

    def forward(self, x, mask):  # mask: (B, T) bool, True = real token
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q, k)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask[:, None, None, :],  # broadcast over heads and queries
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_mult, dropout, max_len):
        super().__init__()
        self.n1 = nn.LayerNorm(d_model)
        self.attn = RoPEAttention(d_model, n_heads, dropout, max_len)
        self.n2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(ff_mult * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = x + self.drop(self.attn(self.n1(x), mask))
        x = x + self.drop(self.ff(self.n2(x)))
        return x


class W2VTransformer(nn.Module):
    def __init__(self, embedding_matrix: torch.Tensor, d_model=128, n_layers=4, n_heads=4,
                 ff_mult=4, dropout=0.1, max_len=512, n_outputs=2, freeze_embeddings=True):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(
            embedding_matrix, freeze=freeze_embeddings, padding_idx=PAD)
        self.in_proj = nn.Linear(embedding_matrix.size(1), d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ff_mult, dropout, max_len) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, n_outputs))

    def forward(self, ids, mask):
        x = self.in_proj(self.embed(ids))
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.norm(x)
        m = mask.unsqueeze(-1).to(x.dtype)  # masked mean pooling
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for ids, mask, y in loader:
        ids, mask, y = ids.to(device), mask.to(device), y.to(device)
        total += F.mse_loss(model(ids, mask), y, reduction="sum").item()
        n += y.numel()
    return total / n


def train(model, train_loader, val_loader, epochs=20, lr=3e-4, weight_decay=0.01,
          warmup_frac=0.05, grad_clip=1.0, device=None, save_path="best.pt"):
    device = device or ("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=weight_decay)

    total_steps = epochs * len(train_loader)
    warmup = max(1, int(warmup_frac * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    best = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for ids, mask, y in train_loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = F.mse_loss(model(ids, mask), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item() * y.size(0)
            seen += y.size(0)

        val = evaluate(model, val_loader, device)
        print(f"epoch {epoch:3d} | train mse {running / seen:.4f} | val mse {val:.4f} "
              f"| lr {sched.get_last_lr()[0]:.2e}")
        if val < best:
            best = val
            torch.save(model.state_dict(), save_path)
    print(f"best val mse: {best:.4f}")
    return best


# --------------------------------------------------------------------------- #
# Demo with synthetic data (replace with your own texts / 2-dim targets)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    random.seed(0); np.random.seed(0); torch.manual_seed(0)

    # words = ["good", "bad", "great", "terrible", "movie", "food", "service", "slow",
    #          "fast", "amazing", "boring", "the", "was", "very", "quite", "not"]
    # texts, targets = [], []
    # for _ in range(2000):
    #     toks = random.choices(words, k=random.randint(4, 15))
    #     texts.append(" ".join(toks))
    #     pos = sum(t in ("good", "great", "amazing", "fast") for t in toks)
    #     neg = sum(t in ("bad", "terrible", "boring", "slow") for t in toks)
    #     targets.append([pos - neg, len(toks) / 5])
    # targets = np.array(targets, dtype=np.float32)

    # df = pd.read_csv("../data/dataset-fb-valence-arousal-anon.csv")
    # # clean up the nan
    # df = df.dropna(subset=["Anonymized Message", "Valence1", "Valence2", "Arousal1", "Arousal2"]).reset_index(drop=True)
    # texts = list(df['Anonymized Message'])
    # valence = (df['Valence1'] + df['Valence2']) / 2
    # arousal = (df['Arousal1'] + df['Arousal2']) / 2
    # targets = np.stack([valence.to_numpy(), arousal.to_numpy()], axis = 1)
    df = pd.read_csv("../data/emobank.csv")
    df = df.dropna(subset=["text", "V", "A"]).reset_index(drop=True)
    texts = df['text']
    valence = df['V']
    arousal = df['A']
    targets = np.stack([valence.to_numpy(), arousal.to_numpy()], axis = 1)

    # Standardise targets (important for multi-output regression with different scales)
    # mu, sd = targets.mean(0), targets.std(0)
    # targets = (targets - mu) / sd

    # Use pretrained=True for real work (Google News 300d); small self-trained w2v keeps the demo fast
    kv = load_word2vec(texts, pretrained=True, dim=100)
    vocab, emb_matrix = build_vocab_and_matrix(texts, kv)

    split = int(0.9 * len(texts))
    train_ds = TextRegressionDataset(texts[:split], targets[:split], vocab)
    val_ds = TextRegressionDataset(texts[split:], targets[split:], vocab)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=128, collate_fn=collate)

    model = W2VTransformer(emb_matrix, d_model=128, n_layers=3, n_heads=4, freeze_embeddings=True)
    print(f"trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    train(model, train_loader, val_loader, epochs=15, lr=1e-3)