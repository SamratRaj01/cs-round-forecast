"""Match-level train / val / test split (70 / 10 / 20), fixed once for all models.

Rounds from one match always stay together: the split unit is `matchId`, and
there is exactly one Inferno demo per match (docs/schema.md).

Stratification: matches are grouped by subset (LAN / Online) and, within each
subset, by tercile of the match's CT round-win rate. Each group is shuffled
with the seed and divided 70 / 10 / 20, so every split gets a similar mix of
LAN / Online and of CT-heavy / balanced / T-heavy matches. The win rate is used
only to assign matches to splits; it is never a model input.

The 5 Stage A demos were examined in the EDA before the split existed, so they
are pinned to train; the other matches are stratified as above. All later
exploration uses training matches only.

    python -m src.split            # build data/processed/split.csv (+ balance report)
    from src.split import load_split
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean import build_round_table
from src.load import demo_paths, stage_a_paths

PROCESSED_DIR = Path("data/processed")
ROUND_TABLE = PROCESSED_DIR / "round_table_all.csv"
SPLIT_CSV = PROCESSED_DIR / "split.csv"
SPLIT_META = PROCESSED_DIR / "split.json"
FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}
SEED = 0
N_RATE_BINS = 3
SPLITS = tuple(FRACTIONS)


def match_table(rounds: pd.DataFrame) -> pd.DataFrame:
    """One row per match from the round table, using kept rounds only."""
    kept = rounds[rounds.drop_reason.fillna("") == ""]
    return (
        kept.assign(ct_win=kept.winningSide.eq("CT"))
        .groupby("matchId", sort=True)
        .agg(demoId=("demoId", "first"), subset=("subset", "first"),
             matchDate=("matchDate", "first"), n_rounds=("roundNum", "size"),
             ct_wins=("ct_win", "sum"))
        .assign(ct_rate=lambda d: d.ct_wins / d.n_rounds)
        .reset_index()
    )


def _allocate(n: int, fractions: dict[str, float]) -> dict[str, int]:
    """Split n items by fractions with largest-remainder rounding (sums to n)."""
    raw = {k: n * f for k, f in fractions.items()}
    counts = {k: int(np.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[: n - sum(counts.values())]:
        counts[k] += 1
    return counts


def make_split(matches: pd.DataFrame, seed: int = SEED,
               fractions: dict[str, float] = FRACTIONS, n_bins: int = N_RATE_BINS,
               pin_train: frozenset[str] = frozenset()) -> pd.DataFrame:
    """Assign every match to exactly one split. Deterministic for a given seed.

    `pin_train` holds matchIds that must go to train (matches already examined
    during EDA). The remaining matches are stratified and divided as usual.
    """
    if matches.matchId.duplicated().any():
        raise ValueError("duplicate matchId in match table")
    unknown = set(pin_train) - set(matches.matchId)
    if unknown:
        raise ValueError(f"pinned matchIds not in match table: {sorted(unknown)}")
    pinned = matches[matches.matchId.isin(pin_train)].assign(
        split="train", stratum="pinned", rate_bin=-1, pinned=True)
    rest = _stratified(matches[~matches.matchId.isin(pin_train)], seed, fractions, n_bins)
    out = pd.concat([pinned, rest.assign(pinned=False)], ignore_index=True)
    return out.sort_values("matchId").reset_index(drop=True)


def _stratified(matches: pd.DataFrame, seed: int, fractions: dict[str, float], n_bins: int) -> pd.DataFrame:
    m = matches.sort_values("matchId").reset_index(drop=True).copy()
    # Tercile of CT win rate within each subset; ranking first breaks ties.
    m["rate_bin"] = m.groupby("subset").ct_rate.transform(
        lambda s: pd.qcut(s.rank(method="first"), n_bins, labels=False))
    m["stratum"] = m.subset + "_" + m.rate_bin.astype(str)

    # Each stratum is divided 70 / 10 / 20 on its own (largest-remainder
    # rounding), so totals can differ from the global target by a match or two.
    rng = np.random.default_rng(seed)
    m["split"] = ""
    for _, idx in sorted(m.groupby("stratum").groups.items()):
        order = rng.permutation(np.asarray(idx))
        start = 0
        for name, n in _allocate(len(order), fractions).items():
            m.loc[order[start:start + n], "split"] = name
            start += n
    if (m.split == "").any():
        raise AssertionError("some matches were not assigned")
    return m


def load_split(path: Path = SPLIT_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def balance_report(split: pd.DataFrame, rounds: pd.DataFrame) -> pd.DataFrame:
    kept = rounds[rounds.drop_reason.fillna("") == ""].merge(split[["matchId", "split"]], on="matchId")
    per_round = kept.groupby("split").agg(
        rounds=("roundNum", "size"),
        ct_win_rate=("winningSide", lambda s: s.eq("CT").mean()),
        planted=("planted", "mean"),
        overtime=("roundNum", lambda s: (s > 30).sum()),
        scored_frames=("n_scored", "sum"),
    )
    per_match = split.groupby("split").agg(
        matches=("matchId", "size"),
        lan=("subset", lambda s: s.eq("lan").sum()),
        online=("subset", lambda s: s.eq("online").sum()),
        match_ct_rate_sd=("ct_rate", "std"),
    )
    out = per_match.join(per_round).loc[list(SPLITS)]
    out["match_frac"] = out.matches / out.matches.sum()
    out["first_date"] = split.groupby("split").matchDate.min().loc[list(SPLITS)].pipe(pd.to_datetime, unit="ms").dt.date
    out["last_date"] = split.groupby("split").matchDate.max().loc[list(SPLITS)].pipe(pd.to_datetime, unit="ms").dt.date
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rebuild-rounds", action="store_true", help="re-read all demos for the round table")
    parser.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = parser.parse_args()

    if SPLIT_CSV.exists() and not args.force:
        sys.exit(f"{SPLIT_CSV} exists; the split is fixed. Use --force only if you mean to replace it.")

    if ROUND_TABLE.exists() and not args.rebuild_rounds:
        rounds = pd.read_csv(ROUND_TABLE, keep_default_na=False)
    else:
        paths = demo_paths()
        print(f"reading {len(paths)} demos for the round table...", file=sys.stderr)
        rounds = build_round_table(paths, workers=args.workers)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        rounds.to_csv(ROUND_TABLE, index=False)

    matches = match_table(rounds)
    stage_a_demos = {p.name.removesuffix(".json.xz") for p in stage_a_paths()}
    pin = frozenset(matches.matchId[matches.demoId.isin(stage_a_demos)])
    split = make_split(matches, seed=args.seed, pin_train=pin)
    split.to_csv(SPLIT_CSV, index=False)
    SPLIT_META.write_text(json.dumps({
        "seed": args.seed, "fractions": FRACTIONS, "n_rate_bins": N_RATE_BINS,
        "stratified_by": ["subset", "ct_rate tercile within subset"],
        "pinned_to_train": sorted(pin),
        "pinned_reason": "Stage A demos examined in the EDA before the split",
        "counts": split.split.value_counts().reindex(SPLITS).to_dict(),
    }, indent=2))

    pd.set_option("display.width", 200)
    print(balance_report(split, rounds).round(3).to_string())
    print("\nMatches per stratum:")
    print(pd.crosstab(split.stratum, split.split).loc[:, list(SPLITS)].to_string())
    print(f"\nsplit -> {SPLIT_CSV}")


if __name__ == "__main__":
    main()
