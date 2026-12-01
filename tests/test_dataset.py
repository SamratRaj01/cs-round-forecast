"""Sequences, padding masks, train-only scaling, and causality of the neural models."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.dataset import RoundSequences, Scaler, collate
from src.models.recurrent import SequenceModel, masked_bce

FEATS = ["a", "b"]


def frames(lengths=(5, 3, 7), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for r, n in enumerate(lengths):
        for j in range(n):
            rows.append({"round_key": f"r{r}", "frame_idx": j, "y": r % 2,
                         "a": rng.normal(10, 2), "b": float(rng.integers(0, 5))})
    return pd.DataFrame(rows)


def test_scaler_uses_training_statistics_only():
    train, test = frames(seed=0), frames(seed=1)
    test["a"] += 100
    s = Scaler.fit(train, FEATS)
    assert np.allclose(s.mean, train[FEATS].mean().values)
    assert np.allclose(s.transform(train).mean(axis=0), 0, atol=1e-5)
    assert s.transform(test)[:, 0].mean() > 40          # test is not re-centred


def test_constant_feature_is_not_divided_by_zero():
    f = frames()
    f["b"] = 3.0
    assert np.isfinite(Scaler.fit(f, FEATS).transform(f)).all()


def test_padding_mask_and_lengths():
    f = frames(lengths=(5, 3, 7))
    ds = RoundSequences(f, Scaler.fit(f, FEATS))
    x, y, mask, lengths = collate([ds[i] for i in range(len(ds))])
    assert x.shape == (3, 7, 2)
    assert lengths.tolist() == [5, 3, 7]
    assert mask.sum(1).tolist() == [5, 3, 7]
    assert mask[1].tolist() == [True] * 3 + [False] * 4
    assert (x[~mask] == 0).all()                         # padding is zeros
    assert y.tolist() == [0.0, 1.0, 0.0]                 # one label per round


def test_rounds_with_two_labels_are_rejected():
    f = frames()
    f.loc[1, "y"] = 1 - f.loc[1, "y"]
    with pytest.raises(ValueError):
        RoundSequences(f, Scaler.fit(f, FEATS))


def test_masked_loss_ignores_padding():
    logits = torch.tensor([[0.0, 0.0, 50.0], [0.0, 0.0, 0.0]])
    y = torch.tensor([1.0, 0.0])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    expected = torch.full((5,), np.log(2.0)).mean()
    assert masked_bce(logits, y, mask).item() == pytest.approx(expected.item(), rel=1e-6)


@pytest.mark.parametrize("cell", ["gru", "lstm", "mlp"])
def test_outputs_at_real_frames_ignore_padding(cell):
    torch.manual_seed(0)
    m = SequenceModel(2, cell=cell, hidden=8, layers=2, dropout=0.0, proj=4).eval()
    x = torch.randn(1, 5, 2)
    padded = torch.cat([x, torch.randn(1, 4, 2) * 100], dim=1)   # junk padding
    with torch.no_grad():
        assert torch.allclose(m(x), m(padded)[:, :5], atol=1e-6)


@pytest.mark.parametrize("cell", ["gru", "lstm", "mlp"])
def test_causal_future_frames_do_not_change_past_outputs(cell):
    torch.manual_seed(0)
    m = SequenceModel(2, cell=cell, hidden=8, layers=2, dropout=0.0, proj=4).eval()
    x = torch.randn(1, 10, 2)
    x2 = x.clone()
    x2[:, 6:] += 5.0
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-6)
    assert not torch.allclose(a[:, 6:], b[:, 6:])


def test_hidden_state_starts_fresh_each_round():
    # the same round gives the same outputs whether it is batched alone or after another round
    torch.manual_seed(0)
    m = SequenceModel(2, cell="gru", hidden=8, layers=1, dropout=0.0, proj=4).eval()
    r1, r2 = torch.randn(1, 6, 2), torch.randn(1, 6, 2)
    with torch.no_grad():
        alone = m(r2)
        batched = m(torch.cat([r1, r2]))[1:]
    assert torch.allclose(alone, batched, atol=1e-6)


def test_mlp_has_no_memory_and_gru_does():
    torch.manual_seed(0)
    x = torch.randn(1, 8, 2)
    x2 = x.clone()
    x2[:, 2] += 5.0                      # change frame 2 only
    for cell, memory in (("mlp", False), ("gru", True)):
        m = SequenceModel(2, cell=cell, hidden=8, layers=1, dropout=0.0, proj=4).eval()
        with torch.no_grad():
            changed_later = not torch.allclose(m(x)[:, 3:], m(x2)[:, 3:], atol=1e-6)
        assert changed_later == memory
