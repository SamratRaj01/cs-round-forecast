"""Seeds and run bookkeeping shared by every training script."""
from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from importlib import metadata

import numpy as np


def set_seeds(seed: int) -> None:
    """Seed Python, numpy and (if installed) torch. LightGBM takes its seed as a parameter."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def environment() -> dict:
    """Versions, platform and git state, saved with every run."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    pkgs = ("numpy", "pandas", "scikit-learn", "lightgbm", "torch", "pyarrow")
    versions = {}
    for p in pkgs:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": versions,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }
