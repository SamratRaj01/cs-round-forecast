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


def test_hybrid_configs_route_exactly_the_movement_features_to_memory():
    from pathlib import Path

    import yaml

    from src.features import CONTACT_FEATURES, POSITION_FEATURES
    from src.models.recurrent import HybridModel
    from src.train import build_model, feature_list

    with_contact = POSITION_FEATURES + CONTACT_FEATURES
    for name, memory_cell, expected in (("hybrid", "gru", POSITION_FEATURES), ("hybrid_twin", "mlp", POSITION_FEATURES),
                                        ("hybrid_contact", "gru", with_contact),
                                        ("hybrid_twin_contact", "mlp", with_contact)):
        cfg = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
        feats = feature_list(cfg["features"])
        m = build_model(cfg["cell"], {"hidden": 8, "layers": 1, "dropout": 0.0}, cfg["rnn"], feats)
        assert isinstance(m, HybridModel) and m.memory_cell == memory_cell
        assert [feats[i] for i in m.memory_idx.tolist()] == expected
