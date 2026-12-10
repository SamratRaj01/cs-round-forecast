"""Hybrid model (memory branch over some features + feed-forward over the current frame) and its twin."""
import pytest
import torch

from src.models.recurrent import HybridModel

D, MEM = 5, [3, 4]          # 5 features; the last two go through the memory branch
OTHER = [0, 1, 2]


def model(memory_cell, seed=0):
    torch.manual_seed(seed)
    return HybridModel(D, MEM, memory_cell=memory_cell, hidden=8, layers=2, dropout=0.0, proj=4).eval()


@pytest.mark.parametrize("memory_cell", ["gru", "mlp"])
def test_outputs_at_real_frames_ignore_padding(memory_cell):
    m = model(memory_cell)
    x = torch.randn(1, 5, D)
    padded = torch.cat([x, torch.randn(1, 4, D) * 100], dim=1)
    with torch.no_grad():
        assert torch.allclose(m(x), m(padded)[:, :5], atol=1e-6)


@pytest.mark.parametrize("memory_cell", ["gru", "mlp"])
def test_causal_future_frames_do_not_change_past_outputs(memory_cell):
    m = model(memory_cell)
    x = torch.randn(1, 10, D)
    x2 = x.clone()
    x2[:, 6:] += 5.0
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-6)
    assert not torch.allclose(a[:, 6:], b[:, 6:])


def test_hidden_state_starts_fresh_each_round():
    m = model("gru")
    r1, r2 = torch.randn(1, 6, D), torch.randn(1, 6, D)
    with torch.no_grad():
        assert torch.allclose(m(r2), m(torch.cat([r1, r2]))[1:], atol=1e-6)


@pytest.mark.parametrize("memory_cell, memory", [("gru", True), ("mlp", False)])
def test_memory_comes_only_from_memory_features(memory_cell, memory):
    """Changing frame 2 changes later outputs only through the memory branch, and only for the GRU."""
    m = model(memory_cell)
    x = torch.randn(1, 8, D)
    for cols, expect in ((MEM, memory), (OTHER, False)):
        x2 = x.clone()
        x2[:, 2, cols] += 5.0
        with torch.no_grad():
            a, b = m(x), m(x2)
        assert not torch.allclose(a[:, 2], b[:, 2])                      # frame 2 itself always reacts
        assert (not torch.allclose(a[:, 3:], b[:, 3:], atol=1e-6)) == expect


def test_twin_matches_hybrid_in_size_except_the_core():
    g, f = model("gru"), model("mlp")
    assert [p.shape for p in g.current.parameters()] == [p.shape for p in f.current.parameters()]
    assert g.head.weight.shape == f.head.weight.shape == (1, 16)


def test_bad_memory_indices_are_rejected():
    with pytest.raises(ValueError):
        HybridModel(D, [], memory_cell="gru")
    with pytest.raises(ValueError):
        HybridModel(D, [5], memory_cell="gru")
