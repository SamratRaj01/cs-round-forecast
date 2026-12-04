"""Evaluation: round weighting, ECE, match bootstrap, fixed random frames, frame-set check."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

from src.evaluate import (bootstrap, both_weightings, breakdown, check_frame_set, ece, frame_logloss, metrics,
                          paired_by_group, random_frame_per_round, round_weights, time_bucket)


def toy():
    # match m1: round a (4 frames, CT won), round b (2 frames, T won); match m2: round c (2 frames, CT won)
    return pd.DataFrame({
        "matchId": ["m1"] * 6 + ["m2"] * 2,
        "round_key": ["a"] * 4 + ["b"] * 2 + ["c"] * 2,
        "frame_idx": [0, 1, 2, 3, 0, 1, 0, 1],
        "t_round": [0.5, 1, 25, 41, 3, 150, 10, 30],
        "phase": ["live"] * 8,
        "y": [1, 1, 1, 1, 0, 0, 1, 1],
        "p": [0.6, 0.7, 0.8, 0.9, 0.4, 0.2, 0.5, 0.9],
        "q": [0.5] * 8,
    })


def test_round_weights_make_rounds_equal():
    w = round_weights(["a", "a", "a", "a", "b", "b", "c", "c"])
    assert np.allclose(w, [0.25] * 4 + [0.5] * 4)


def test_per_frame_logloss_matches_sklearn():
    d = toy()
    assert metrics(d.y, d.p)["logloss"] == pytest.approx(log_loss(d.y, d.p))


def test_round_weighted_logloss_is_mean_of_round_means():
    d = toy()
    ll = frame_logloss(d.y, d.p)
    expected = np.mean([ll[:4].mean(), ll[4:6].mean(), ll[6:].mean()])
    assert both_weightings(d)["round_weighted"]["logloss"] == pytest.approx(expected)


def test_ece_zero_when_calibrated_and_known_value_otherwise():
    y = np.array([1, 0, 1, 0])
    assert ece(y, np.full(4, 0.5), np.ones(4)) == pytest.approx(0)
    # all frames in one bin, mean p 0.9, observed 0.5
    assert ece(y, np.full(4, 0.9), np.ones(4)) == pytest.approx(0.4)


def test_time_buckets_pool_the_tail():
    assert list(time_bucket([0, 19.9, 20, 139.9, 140, 157])) == [0, 0, 20, 120, 140, 140]


def test_bootstrap_point_estimate_and_identical_models():
    d = toy()
    out = bootstrap(d, ["p", "q"], "logloss", "round", B=200, ref="q")
    assert out["models"]["p"]["estimate"] == pytest.approx(both_weightings(d, "p")["round_weighted"]["logloss"])
    assert out["n_matches"] == 2
    d["r"] = d.q
    same = bootstrap(d, ["q", "r"], "logloss", "round", B=200, ref="q")
    assert same["diffs"]["r"]["ci95"] == [0.0, 0.0]


def test_bootstrap_resamples_matches_not_rounds():
    # every bootstrap sample is a mix of whole matches, so with 1 match the CI collapses to the point
    d = toy()
    one = d[d.matchId == "m1"]
    out = bootstrap(one, ["p"], "logloss", "round", B=200)
    lo, hi = out["models"]["p"]["ci95"]
    assert lo == pytest.approx(hi) == pytest.approx(out["models"]["p"]["estimate"])


def test_random_frame_is_one_per_round_and_fixed():
    d = toy()
    a, b = random_frame_per_round(d), random_frame_per_round(d.sample(frac=1, random_state=3))
    assert list(a.round_key) == ["a", "b", "c"]
    assert list(a.frame_idx) == list(b.frame_idx)   # same frames whatever the row order


def test_check_frame_set():
    d = toy()
    exp = d[["round_key", "frame_idx"]]
    check_frame_set(d, "test", expected=exp)
    with pytest.raises(ValueError):
        check_frame_set(d.iloc[1:], "test", expected=exp)
    with pytest.raises(ValueError):
        check_frame_set(pd.concat([d, d.iloc[:1]]), "test", expected=exp)


def test_paired_by_group_matches_breakdown_and_is_zero_for_identical_models():
    df = toy().assign(r=lambda d: d.p, phase=["live"] * 3 + ["planted"] + ["live"] * 2 + ["planted"] * 2)
    out = paired_by_group(df, ["q", "p", "r"], "phase", ref="q", B=200)
    assert set(out.group) == {"live", "planted"} and set(out.model) == {"p", "r"}
    for g in ("live", "planted"):
        want = breakdown(df, "phase", "p").set_index("phase").loc[g, "rw_logloss"] \
            - breakdown(df, "phase", "q").set_index("phase").loc[g, "rw_logloss"]
        row = out[(out.group == g) & (out.model == "p")].iloc[0]
        assert row.estimate == pytest.approx(want)
        assert row.ci_lo <= row.estimate <= row.ci_hi
    same = paired_by_group(df.assign(r=df.q), ["q", "r"], "phase", ref="q", B=200)
    assert (same.estimate == 0).all() and (same.ci_lo == 0).all() and (same.ci_hi == 0).all()
    assert not same.ci_below_zero.any() and not same.ci_above_zero.any()
