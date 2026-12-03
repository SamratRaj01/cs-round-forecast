"""Grid resume: configs already in a partial tuning.csv are skipped, the rest keep their grid index."""
import itertools

import pandas as pd

from src.train import pending_combos

NAMES = ["hidden", "layers", "dropout"]
COMBOS = list(itertools.product([64, 128], [1, 2], [0.0, 0.2]))


def test_no_partial_results_runs_everything():
    assert pending_combos(COMBOS, NAMES, None) == list(enumerate(COMBOS, 1))


def test_skips_finished_configs_after_csv_round_trip(tmp_path):
    done = pd.DataFrame([{**dict(zip(NAMES, c)), "val_rw_logloss": 0.42} for c in COMBOS[:5]])
    done.to_csv(tmp_path / "tuning.csv", index=False)
    todo = pending_combos(COMBOS, NAMES, pd.read_csv(tmp_path / "tuning.csv"))
    assert todo == [(i, c) for i, c in enumerate(COMBOS, 1)][5:]


def test_all_done_leaves_nothing():
    done = pd.DataFrame([dict(zip(NAMES, c)) for c in COMBOS])
    assert pending_combos(COMBOS, NAMES, done) == []
