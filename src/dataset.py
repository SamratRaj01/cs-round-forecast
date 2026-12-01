"""Round sequences for the neural models: scaling, padding and masks.

One round = one sequence of its scored frames. Round-end frames (tick >= endTick)
are always the last frames of a round, so dropping them leaves a prefix of the
round and changes nothing for a causal model; they never enter loss or metrics.

Scaling: per-feature mean / std fit on the scored **training** frames only, then
applied to every split (CLAUDE.md rule 7).

Batches are padded at the end. `mask[b, t]` is True for real frames. A causal
model's output at a real frame never depends on padding (it comes later), and
the loss and metrics use real frames only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass
class Scaler:
    features: list[str]
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, train: pd.DataFrame, features: list[str]) -> "Scaler":
        x = train[features].to_numpy(np.float64)
        std = x.std(axis=0)
        std[std < 1e-8] = 1.0   # constant features: centre only
        return cls(list(features), x.mean(axis=0), std)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return ((df[self.features].to_numpy(np.float64) - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict:
        return {f: {"mean": float(m), "std": float(s)} for f, m, s in zip(self.features, self.mean, self.std)}


class RoundSequences(torch.utils.data.Dataset):
    """Rounds of one split as (x [T, d], y, length) items, in round_key order."""

    def __init__(self, frames: pd.DataFrame, scaler: Scaler):
        d = frames.sort_values(["round_key", "frame_idx"], kind="stable").reset_index(drop=True)
        x = scaler.transform(d)
        keys = d.round_key.to_numpy()
        starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        ends = np.r_[starts[1:], len(d)]
        y = d.y.to_numpy()
        self.x = [torch.from_numpy(x[s:e]) for s, e in zip(starts, ends)]
        self.y = torch.tensor(y[starts], dtype=torch.float32)
        for s, e in zip(starts, ends):          # labels are broadcast: one value per round
            if (y[s:e] != y[s]).any():
                raise ValueError(f"round {keys[s]} has more than one label")
        self.lengths = torch.tensor(ends - starts)
        self.round_keys = keys[starts]
        self.frame_order = d[["round_key", "frame_idx"]]   # row order of flattened predictions

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        return self.x[i], self.y[i], self.lengths[i]


def collate(batch):
    """Pad to the longest round in the batch. Returns x [B, T, d], y [B], mask [B, T], lengths [B]."""
    xs, ys, lengths = zip(*batch)
    x = pad_sequence(list(xs), batch_first=True)
    lengths = torch.stack(lengths)
    mask = torch.arange(x.shape[1])[None, :] < lengths[:, None]
    return x, torch.stack(ys), mask, lengths
