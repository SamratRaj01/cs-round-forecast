"""Model 3 (GRU), 3b (LSTM) and the MLP snapshot, sharing everything but the core.

    x_t -> Linear(d -> proj) + ReLU -> core -> Dropout -> Linear(hidden -> 1) -> logit_t

core:
    gru / lstm   unidirectional, `layers` deep, dropout between layers; the hidden
                 state starts at zero for every round (never carried across rounds)
    mlp          `layers` x [Linear(-> hidden) + ReLU], dropout between layers;
                 sees frame t only, so it is the memoryless control (decision 8)

All outputs are causal: logit_t depends on frames 1..t only (mlp: frame t only).
"""
from __future__ import annotations

import torch
from torch import nn

CELLS = ("gru", "lstm", "mlp")


class SequenceModel(nn.Module):
    def __init__(self, n_features: int, cell: str = "gru", hidden: int = 128, layers: int = 2,
                 dropout: float = 0.2, proj: int = 64):
        super().__init__()
        if cell not in CELLS:
            raise ValueError(f"cell must be one of {CELLS}")
        self.cell = cell
        self.proj = nn.Sequential(nn.Linear(n_features, proj), nn.ReLU())
        if cell == "mlp":
            blocks = []
            for i in range(layers):
                blocks += [nn.Linear(proj if i == 0 else hidden, hidden), nn.ReLU()]
                if i < layers - 1:
                    blocks.append(nn.Dropout(dropout))
            self.core = nn.Sequential(*blocks)
        else:
            rnn = nn.GRU if cell == "gru" else nn.LSTM
            self.core = rnn(proj, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, T, d] -> logits [B, T]. No initial state is passed: h_0 = 0 per round."""
        h = self.proj(x)
        h = self.core(h) if self.cell == "mlp" else self.core(h)[0]
        return self.head(self.drop(h)).squeeze(-1)


def masked_bce(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy averaged over real frames (per frame, unweighted). y [B] is broadcast."""
    target = y[:, None].expand_as(logits)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * mask).sum() / mask.sum()
