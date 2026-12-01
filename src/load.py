"""Read ESTA demo files (xz-compressed JSON) with the standard library.

One file = one map demo = one match (confirmed for all 289 Inferno demos; see
docs/schema.md). A file is ~100 MB as JSON and ~1 GB in RAM while parsing, so
demos are loaded one at a time.

    from src.load import demo_paths, load_demo
    demo = load_demo(demo_paths()[0])
    demo.meta["matchId"], len(demo.rounds)
"""
from __future__ import annotations

import json
import lzma
from dataclasses import dataclass
from pathlib import Path

from src.download import select

RAW_DIR = Path("data/raw")

# Top-level keys kept as demo metadata. The last six sit after `gameRounds`.
META_KEYS = (
    "mapName", "tickRate",
    "matchId", "demoId", "competitionName", "hltvUrl", "matchDate", "matchName",
)

# Event lists that no planned feature uses (README §5). Dropped after loading to
# cut memory; add them back here if a feature needs them.
UNUSED_ROUND_KEYS = ("weaponFires", "flashes")

# Stage A dev sample: the 5 demos used for the schema check and EDA.
STAGE_A = (("lan", 3), ("online", 2))
STAGE_A_SEED = 0


@dataclass
class Demo:
    meta: dict          # META_KEYS + subset ("lan"/"online") + path
    rounds: list[dict]  # raw `gameRounds` entries, in file order


def demo_paths(subset: str = "all", raw_dir: Path = RAW_DIR) -> list[Path]:
    """All downloaded demo files, sorted. `subset` is "lan", "online" or "all"."""
    subsets = ("lan", "online") if subset == "all" else (subset,)
    return sorted(p for s in subsets for p in (raw_dir / s).glob("*.json.xz"))


def stage_a_paths(raw_dir: Path = RAW_DIR) -> list[Path]:
    """The 5 Stage A demos (3 LAN + 2 Online, seed 0), reproduced from the manifest."""
    paths = []
    for subset, n in STAGE_A:
        for row in select("inferno", subset, n, STAGE_A_SEED):
            paths.append(raw_dir / subset / f"{row['demo_id']}.json.xz")
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Stage A demos not downloaded: {missing}")
    return paths


def load_demo(path: str | Path) -> Demo:
    path = Path(path)
    with lzma.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)

    meta = {key: data.get(key) for key in META_KEYS}
    meta["subset"] = path.parent.name
    meta["path"] = str(path)
    demo_id = path.name.removesuffix(".json.xz")
    if meta["demoId"] != demo_id:
        raise ValueError(f"{path}: demoId {meta['demoId']!r} does not match filename")
    if not meta["matchId"]:
        raise ValueError(f"{path}: missing matchId")

    rounds = data.get("gameRounds") or []
    for rnd in rounds:
        for key in UNUSED_ROUND_KEYS:
            rnd.pop(key, None)
    return Demo(meta=meta, rounds=rounds)
