"""Cross-validation folds: by match, no leakage, test matches never touched, frozen hyperparameters."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.cv import fold_parts, make_folds


@pytest.fixture
def split():
    rng = np.random.default_rng(1)
    n = 120
    return pd.DataFrame({"matchId": [f"m{i:03d}" for i in range(n)], "subset": rng.choice(["lan", "online"], n),
                         "ct_rate": rng.uniform(0.2, 0.8, n), "split": rng.choice(["train", "val", "test"], n, p=[.7, .1, .2])})


def test_folds_cover_train_and_val_once_and_never_test(split):
    f = make_folds(split, 5, 0.1, 0)
    assert set(f.matchId) == set(split.matchId[split.split != "test"]) and f.matchId.is_unique
    sizes = f.fold.value_counts()
    assert set(sizes.index) == set(range(5)) and sizes.max() - sizes.min() <= 1
    assert f.equals(make_folds(split, 5, 0.1, 0))


def test_train_stop_and_held_out_matches_are_disjoint(split):
    f = make_folds(split, 5, 0.1, 0)
    frames = pd.DataFrame({"matchId": np.repeat(split.matchId.values, 3)})   # includes test matches
    for k in range(5):
        p = {n: set(d.matchId) for n, d in fold_parts(frames, f, k).items()}
        assert not (p["train"] & p["val"] or p["train"] & p["test"] or p["val"] & p["test"])
        assert p["train"] | p["val"] | p["test"] == set(f.matchId)
        assert p["test"] == set(f.matchId[f.fold == k])
        assert 0.05 < len(p["val"]) / (len(p["val"]) + len(p["train"])) < 0.15


def test_cv_params_are_the_grid_winners():
    for name, params in yaml.safe_load(Path("configs/cv.yaml").read_text())["models"].items():
        path = Path(f"results/metrics/{name}/run_info.json")
        if not path.exists():
            pytest.skip("runs not available")
        assert json.loads(path.read_text())["params"] == params, name
