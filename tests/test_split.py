"""Match-level split: no match in two splits, deterministic, stratified."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.split import ROUND_TABLE, SPLIT_CSV, SPLITS, _allocate, make_split


def fake_matches(n_lan=124, n_online=165, seed=1):
    rng = np.random.default_rng(seed)
    n = n_lan + n_online
    return pd.DataFrame({
        "matchId": [f"m{i:04d}" for i in range(n)],
        "demoId": [f"d{i:04d}" for i in range(n)],
        "subset": ["lan"] * n_lan + ["online"] * n_online,
        "matchDate": rng.integers(0, 10**12, n),
        "n_rounds": rng.integers(16, 40, n),
        "ct_wins": 0,
        "ct_rate": rng.uniform(0.2, 0.8, n),
    })


def test_allocate_sums_and_rounds():
    for n in range(0, 60):
        counts = _allocate(n, {"train": 0.7, "val": 0.1, "test": 0.2})
        assert sum(counts.values()) == n
        assert abs(counts["train"] - 0.7 * n) < 1 + 1e-9


def test_every_match_in_exactly_one_split():
    split = make_split(fake_matches())
    assert split.matchId.is_unique
    assert set(split.split) == set(SPLITS)
    groups = [set(split.matchId[split.split == s]) for s in SPLITS]
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            assert not groups[i] & groups[j]
    assert sum(len(g) for g in groups) == len(split)


def test_deterministic_and_seed_dependent():
    m = fake_matches()
    a = make_split(m, seed=0).set_index("matchId").split
    b = make_split(m.sample(frac=1, random_state=3), seed=0).set_index("matchId").split
    c = make_split(m, seed=1).set_index("matchId").split
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())
    assert (a.sort_index() != c.sort_index()).any()


def test_fractions_and_strata():
    split = make_split(fake_matches())
    frac = split.split.value_counts(normalize=True)
    assert abs(frac["train"] - 0.7) < 0.02
    assert abs(frac["val"] - 0.1) < 0.02
    assert abs(frac["test"] - 0.2) < 0.02
    # every stratum (subset x CT-rate tercile) is represented in every split
    table = pd.crosstab(split.stratum, split.split)
    assert (table > 0).all().all()
    assert len(table) == 6


def test_pinned_matches_go_to_train_and_rest_is_stratified():
    m = fake_matches()
    pin = frozenset(m.matchId.iloc[[0, 5, 200, 250, 288]])
    split = make_split(m, pin_train=pin)
    assert split.matchId.is_unique and len(split) == len(m)
    assert (split.loc[split.matchId.isin(pin), "split"] == "train").all()
    assert split.loc[split.matchId.isin(pin), "pinned"].all()
    rest = split[~split.pinned]
    assert (pd.crosstab(rest.stratum, rest.split) > 0).all().all()
    with pytest.raises(ValueError):
        make_split(m, pin_train=frozenset({"not-a-match"}))


def test_duplicate_match_rejected():
    m = fake_matches()
    with pytest.raises(ValueError):
        make_split(pd.concat([m, m.iloc[:1]]))


@pytest.mark.skipif(not (SPLIT_CSV.exists() and ROUND_TABLE.exists()), reason="no saved split")
def test_saved_split_keeps_rounds_of_a_match_together():
    split = pd.read_csv(SPLIT_CSV)
    rounds = pd.read_csv(ROUND_TABLE, keep_default_na=False)
    assert split.matchId.is_unique
    assert set(rounds.matchId) == set(split.matchId)
    merged = rounds.merge(split[["matchId", "split"]], on="matchId")
    assert (merged.groupby("matchId").split.nunique() == 1).all()
    # one demo per match, so demoId gives the same grouping
    assert (merged.groupby("demoId").split.nunique() == 1).all()
