"""Cross-round GRU: state carried within a match, causal, never across matches; chunked run = one full pass."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.dataset import MatchSequences, RoundSequences, Scaler, collate_matches
from src.models.recurrent import SequenceModel
from src.train import _rnn_predict, match_chunks

FEATS = ["a", "b"]


def frames(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in ("m0", "m1", "m2"):
        for r in range(1, 4):
            y = int(rng.integers(2))
            for i in range(int(rng.integers(5, 12))):
                rows.append({"round_key": f"{m}_{r:02d}", "frame_idx": i, "y": y, "a": rng.normal(), "b": rng.normal()})
    return pd.DataFrame(rows).sort_values(["round_key", "frame_idx"]).reset_index(drop=True)


def model(layers=1):
    torch.manual_seed(0)
    return SequenceModel(2, "gru", hidden=8, layers=layers, dropout=0.3, proj=4).eval()


def predict(df, m, scaler):
    return _rnn_predict(m, MatchSequences(df, scaler), batch_size=2)


def test_one_sequence_per_match_in_prediction_order():
    df = frames()
    ds = MatchSequences(df, Scaler.fit(df, FEATS))
    assert len(ds) == 3 and int(ds.lengths.sum()) == len(df)
    assert ds.frame_order.equals(df[["round_key", "frame_idx"]])
    np.testing.assert_array_equal(ds.frame_y, df.y)
    np.testing.assert_array_equal(np.bincount(ds.frame_round), df.groupby("round_key").size())


def test_round_dataset_exposes_the_same_frame_labels():
    df = frames()
    s = Scaler.fit(df, FEATS)
    a, b = RoundSequences(df, s), MatchSequences(df, s)
    np.testing.assert_array_equal(a.frame_y, b.frame_y)
    np.testing.assert_array_equal(a.frame_round, b.frame_round)


def test_earlier_rounds_matter_later_rounds_and_other_matches_do_not():
    df, m = frames(), model()
    s = Scaler.fit(df, FEATS)
    base = predict(df, m, s)
    changed = df.copy()
    hit = changed.round_key == "m1_02"
    changed.loc[hit, "a"] += 3
    new = predict(changed, m, s)
    same = np.isclose(base, new, atol=1e-7)
    assert same[(df.round_key < "m1_02") | df.round_key.str.startswith("m2")].all()
    assert not same[df.round_key == "m1_03"].any()           # the state crosses the round boundary
    per_round = _rnn_predict(m, RoundSequences(df, s))
    per_round_new = _rnn_predict(m, RoundSequences(changed, s))
    assert np.isclose(per_round, per_round_new)[df.round_key == "m1_03"].all()     # the usual GRU resets


@pytest.mark.parametrize("layers", [1, 2])
def test_chunks_carry_the_state(layers):
    df, m = frames(), model(layers)
    ds = MatchSequences(df, Scaler.fit(df, FEATS))
    x, y, mask, _ = collate_matches([ds[i] for i in range(3)])
    full = m(x)
    state, out, n = None, [], 0
    for xc, yc, mc in match_chunks(x, y, mask, 7):
        logits, state = m.step(xc, state)
        out.append(logits)
        n += int(mc.sum())
        assert xc.shape[1] <= 7 and yc.shape == mc.shape
    torch.testing.assert_close(torch.cat(out, 1), full)
    assert n == len(df)
