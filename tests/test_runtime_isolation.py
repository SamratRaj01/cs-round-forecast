"""torch and LightGBM each bundle an OpenMP runtime on macOS; whichever library loads second
segfaults when it runs parallel code. Each training branch must load only its own library.
Run in fresh subprocesses: a segfault would otherwise take pytest down with it."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LGBM_BRANCH = """
import sys
import numpy as np
from src.models.baselines import ConstantModel, lgb_datasets, predict_lgbm, train_lgbm
from src.utils import set_seeds
set_seeds(0)
assert "torch" not in sys.modules, "the LightGBM branch loaded torch"
import lightgbm as lgb
X = np.random.default_rng(0).random((50_000, 20)); y = (X[:, 0] > .5).astype(int)
lgb.train({"objective": "binary", "verbose": -1, "num_threads": 4}, lgb.Dataset(X, y), 10)
print("ok")
"""


def run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)


def test_lightgbm_branch_never_loads_torch_and_trains():
    r = run(LGBM_BRANCH)
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr[-2000:]}"
    assert r.stdout.strip().endswith("ok")
