"""Neural decoders: detection events -> probability that the logical observable flipped."""
from __future__ import annotations

from itertools import pairwise

import numpy as np
import torch
from torch import nn


class TransformerDecoder(nn.Module):
    """Treats every detector as a token.

    A token's embedding = its value (fired / quiet) + a learned per-detector
    embedding + an MLP of its (row, col, round) coordinates. A [CLS] token reads
    out the logical flip.
    """

    coords: torch.Tensor

    def __init__(self, coords: np.ndarray, d_model: int = 64, heads: int = 4, layers: int = 3):
        super().__init__()
        c = torch.as_tensor(coords, dtype=torch.float32)
        c = (c - c.mean(0)) / (c.std(0, unbiased=False) + 1e-6)
        self.register_buffer("coords", c)
        self.value = nn.Embedding(2, d_model)
        self.slot = nn.Embedding(c.shape[0], d_model)
        self.pos = nn.Sequential(nn.Linear(c.shape[1], d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, det: torch.Tensor) -> torch.Tensor:
        b = det.shape[0]
        idx = torch.arange(self.coords.shape[0], device=det.device)
        x = self.value(det.long()) + (self.slot(idx) + self.pos(self.coords))[None]
        x = torch.cat([self.cls.expand(b, -1, -1), x], dim=1)
        return self.head(self.encoder(x)[:, 0]).squeeze(-1)


class MLPDecoder(nn.Module):
    """Small fully connected baseline."""

    def __init__(self, num_detectors: int, hidden: int = 256, layers: int = 3):
        super().__init__()
        dims = [num_detectors] + [hidden] * layers
        blocks = []
        for a, b in pairwise(dims):
            blocks += [nn.Linear(a, b), nn.GELU()]
        self.net = nn.Sequential(*blocks, nn.Linear(hidden, 1))

    def forward(self, det: torch.Tensor) -> torch.Tensor:
        return self.net(det.float()).squeeze(-1)


class GraphDecoder(nn.Module):
    """Three rounds of mean message passing over nearby detector coordinates."""

    coordinates: torch.Tensor
    neighbors: torch.Tensor

    def __init__(self, coords: np.ndarray, width: int = 32):
        super().__init__()
        coordinates = torch.as_tensor(coords, dtype=torch.float32)
        span = coordinates.amax(0) - coordinates.amin(0)
        normalized = (coordinates - coordinates.amin(0)) / span.clamp_min(1)
        distances = torch.cdist(coordinates, coordinates)
        distances.fill_diagonal_(float("inf"))
        neighbors = distances.argsort(dim=1, stable=True)[:, :min(6, len(coordinates) - 1)]
        self.register_buffer("coordinates", normalized, persistent=False)
        self.register_buffer("neighbors", neighbors, persistent=False)
        self.embed = nn.Linear(coords.shape[1] + 1, width)
        self.layers = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(3))
        self.head = nn.Linear(2 * width, 1)

    def forward(self, det: torch.Tensor) -> torch.Tensor:
        features = torch.cat([det.float().unsqueeze(-1), self.coordinates.expand(len(det), -1, -1)], dim=-1)
        features = torch.relu(self.embed(features))
        for layer in self.layers:
            messages = features[:, self.neighbors, :].mean(dim=2)
            features = features + torch.relu(layer(torch.cat([features, messages], dim=-1)))
        pooled = torch.cat([features.mean(dim=1), features.amax(dim=1)], dim=-1)
        return self.head(pooled).squeeze(-1)


def build_model(kind: str, coords: np.ndarray) -> nn.Module:
    if kind == "transformer":
        return TransformerDecoder(coords)
    if kind == "graph":
        return GraphDecoder(coords)
    if kind == "mlp":
        return MLPDecoder(coords.shape[0])
    raise ValueError(f"unknown model {kind!r}")
