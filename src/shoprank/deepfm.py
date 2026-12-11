"""DeepFM click-through-rate model in plain PyTorch.

logit = linear term + FM second-order interactions + MLP over the same embeddings.
"""
from __future__ import annotations

import zlib

import numpy as np
import torch
from torch import nn


def hash_column(values, n_buckets: int, salt: str = "") -> np.ndarray:
    """Deterministically hash categorical values into [0, n_buckets).

    crc32 is used instead of Python's hash(), which changes between processes.
    """
    return np.fromiter(
        (zlib.crc32(f"{salt}={v}".encode()) % n_buckets for v in values), dtype=np.int64, count=len(values)
    )


class DeepFM(nn.Module):
    def __init__(self, field_dims, embed_dim: int = 16, mlp_dims=(256, 128), dropout: float = 0.1):
        """field_dims[i] is the number of distinct ids (hash buckets) of field i."""
        super().__init__()
        offsets = np.concatenate([[0], np.cumsum(field_dims)[:-1]])
        self.register_buffer("offsets", torch.as_tensor(offsets, dtype=torch.long))
        total = int(np.sum(field_dims))
        self.embedding = nn.Embedding(total, embed_dim)
        self.linear = nn.Embedding(total, 1)
        self.bias = nn.Parameter(torch.zeros(1))
        layers, in_dim = [], len(field_dims) * embed_dim
        for h in mlp_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)
        nn.init.normal_(self.embedding.weight, std=0.01)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: LongTensor [batch, n_fields] of per-field ids. Returns logits [batch]."""
        x = x + self.offsets  # shift each field into its own id range
        emb = self.embedding(x)  # [B, F, D]
        linear = self.linear(x).sum(dim=1) + self.bias  # [B, 1]
        # FM trick: sum_{i<j} <v_i, v_j> = 0.5 * ((sum v)^2 - sum v^2)
        square_of_sum = emb.sum(dim=1).pow(2)
        sum_of_square = emb.pow(2).sum(dim=1)
        fm = 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True)  # [B, 1]
        deep = self.mlp(emb.flatten(start_dim=1))  # [B, 1]
        return (linear + fm + deep).squeeze(1)


def train_epoch(model, loader, optimizer, device="cpu") -> float:
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device).float()
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(yb)
        n += len(yb)
    return total / max(n, 1)


@torch.no_grad()
def predict_proba(model, loader, device="cpu") -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(xb.to(device))).cpu().numpy() for xb, _ in loader]
    return np.concatenate(out)
