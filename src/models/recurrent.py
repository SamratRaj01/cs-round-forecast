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

    def step(self, x: torch.Tensor, state=None):
        """Like forward, but continues from `state` and returns (logits, new state). Cross-round GRU only."""
        h, state = self.core(self.proj(x), state)
        return self.head(self.drop(h)).squeeze(-1), state


def _mlp(d_in: int, hidden: int, layers: int, dropout: float) -> nn.Sequential:
    blocks = []
    for i in range(layers):
        blocks += [nn.Linear(d_in if i == 0 else hidden, hidden), nn.ReLU()]
        if i < layers - 1:
            blocks.append(nn.Dropout(dropout))
    return nn.Sequential(*blocks)


class HybridModel(nn.Module):
    """Hybrid (Model 4): memory over some features, feed-forward over the whole current frame.

        memory branch   x_t[mem] -> Linear(-> proj) + ReLU -> GRU (memory_cell="gru")
                                                           or MLP (memory_cell="mlp": the twin, no memory)
        current branch  x_t      -> Linear(-> proj) + ReLU -> MLP
        head            concat(memory, current) -> Dropout -> Linear(2 * hidden -> 1)

    Both branches share hidden / layers / dropout. The twin differs from the hybrid only in the
    memory core, so hybrid − twin isolates memory over the memory features. The GRU state starts
    at zero every round; every output is causal.
    """

    def __init__(self, n_features: int, memory_idx: list[int], memory_cell: str = "gru", hidden: int = 128,
                 layers: int = 1, dropout: float = 0.2, proj: int = 64):
        super().__init__()
        if memory_cell not in ("gru", "mlp"):
            raise ValueError("memory_cell must be 'gru' or 'mlp'")
        if not memory_idx or min(memory_idx) < 0 or max(memory_idx) >= n_features:
            raise ValueError(f"memory_idx must be non-empty indices into {n_features} features")
        self.memory_cell = memory_cell
        self.register_buffer("memory_idx", torch.tensor(memory_idx, dtype=torch.long), persistent=False)
        self.memory_proj = nn.Sequential(nn.Linear(len(memory_idx), proj), nn.ReLU())
        if memory_cell == "gru":
            self.memory = nn.GRU(proj, hidden, num_layers=layers, batch_first=True,
                                 dropout=dropout if layers > 1 else 0.0)
        else:
            self.memory = _mlp(proj, hidden, layers, dropout)
        self.current = nn.Sequential(nn.Linear(n_features, proj), nn.ReLU(), _mlp(proj, hidden, layers, dropout))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, T, d] -> logits [B, T]. No initial state is passed: h_0 = 0 per round."""
        m = self.memory_proj(x.index_select(-1, self.memory_idx))
        m = self.memory(m)[0] if self.memory_cell == "gru" else self.memory(m)
        h = torch.cat([m, self.current(x)], dim=-1)
        return self.head(self.drop(h)).squeeze(-1)


def masked_bce(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy averaged over real frames (per frame, unweighted). y [B] is broadcast."""
    target = y[:, None].expand_as(logits)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * mask).sum() / mask.sum()
