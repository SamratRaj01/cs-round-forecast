"""Decide which rounds to keep, and log why the others were dropped.

Every round gets one row in the round table. A row has a `drop_reason`
(empty if kept) and `flags` (problems worth knowing about that do not drop the
round on their own). Drop rules, checked in this order:

    warmup          isWarmup is True
    no_winner       winningSide is not "CT" or "T"
    too_few_frames  fewer than MIN_SCORED_FRAMES frames before endTick
    restarted       the same roundNum appears again later in the demo; the
                    earlier copy is dropped and the replay kept

Flags (kept rounds only):

    score_mismatch    start score differs from the previous kept round's end
                      score for the same team, or the end score does not add
                      exactly one win for winningSide
    roundnum_gap      roundNum is not the previous kept roundNum + 1
    starts_late       the first kept round of the demo is not round 1
    frames_unsorted   frame ticks are not strictly increasing
    first_frame_off   first frame is not within one frame interval after
                      freezeTimeEndTick
    big_gap           a gap between scored frames is over MAX_GAP_S seconds
    alive_player_left a player alive in one scored frame is missing from the
                      next (mid-round disconnect); the round is kept because
                      the team really plays a player down

    python -m src.clean                 # the 5 Stage A demos
    python -m src.clean --all           # every downloaded demo
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src.load import Demo, demo_paths, load_demo, stage_a_paths

MIN_SCORED_FRAMES = 10   # 5 s; real fast rounds have ~40 (decisions.md, EDA)
MAX_GAP_S = 1.0          # 2 Hz sampling; longest gap in Stage A was 0.71 s
PROCESSED_DIR = Path("data/processed")


# ---------------------------------------------------------------- phases / label

def is_planted(rnd: dict) -> bool:
    """A round counts as planted only if the plant came before the round ended."""
    plant = rnd.get("bombPlantTick")
    return plant is not None and plant < rnd["endTick"]


def frame_phase(tick: int, rnd: dict) -> str:
    """'round_end' (excluded from loss and metrics), 'planted' or 'live'.

    Round end is checked first, so a plant recorded after endTick never makes
    a frame 'planted'. There is no freeze phase: ESTA has no freeze-time frames.
    """
    if tick >= rnd["endTick"]:
        return "round_end"
    if is_planted(rnd) and tick >= rnd["bombPlantTick"]:
        return "planted"
    return "live"


def round_label(rnd: dict) -> int:
    """1 if CT won the round, 0 if T won. Broadcast to every frame of the round."""
    side = rnd["winningSide"]
    if side not in ("CT", "T"):
        raise ValueError(f"round {rnd.get('roundNum')}: winningSide {side!r}")
    return int(side == "CT")


# ---------------------------------------------------------------- round table

def _round_row(rnd: dict, meta: dict) -> dict:
    frames = rnd.get("frames") or []
    ticks = [f["tick"] for f in frames]
    phases = Counter(frame_phase(t, rnd) for t in ticks)
    scored = [f for f in frames if f["tick"] < rnd["endTick"]]
    rate = meta["tickRate"]

    flags = []
    if any(b <= a for a, b in zip(ticks, ticks[1:])):
        flags.append("frames_unsorted")
    # Frames sit on a fixed 0.5 s grid, so the first one lands 0-63 ticks after
    # freeze end. Flag only if it is a whole frame interval or more late (or early).
    if ticks and not 0 <= ticks[0] - rnd["freezeTimeEndTick"] < rate / 2:
        flags.append("first_frame_off")
    scored_ticks = [f["tick"] for f in scored]
    max_gap = max((b - a for a, b in zip(scored_ticks, scored_ticks[1:])), default=0) / rate
    if max_gap > MAX_GAP_S:
        flags.append("big_gap")
    # Players who leave after dying just vanish from the list (harmless). Flag
    # only a player who was alive in the previous scored frame and is gone now:
    # a mid-round disconnect, after which the team really plays a player down.
    for side in ("ct", "t"):
        prev_alive: set = set()
        for f in scored:
            listed = {p["steamID"] for p in f[side]["players"] or []}
            if prev_alive - listed:
                flags.append("alive_player_left")
                break
            prev_alive = {p["steamID"] for p in f[side]["players"] or [] if p["isAlive"]}
        if "alive_player_left" in flags:
            break

    return {
        "matchId": meta["matchId"],
        "demoId": meta["demoId"],
        "subset": meta["subset"],
        "matchDate": meta["matchDate"],
        "tickRate": rate,
        "roundNum": rnd["roundNum"],
        "ctTeam": rnd["ctTeam"],
        "tTeam": rnd["tTeam"],
        "ctScore": rnd["ctScore"],
        "tScore": rnd["tScore"],
        "endCTScore": rnd["endCTScore"],
        "endTScore": rnd["endTScore"],
        "winningSide": rnd["winningSide"],
        "roundEndReason": rnd["roundEndReason"],
        "isWarmup": bool(rnd.get("isWarmup")),
        "planted": is_planted(rnd),
        "ctEqVal": rnd["ctFreezeTimeEndEqVal"],
        "tEqVal": rnd["tFreezeTimeEndEqVal"],
        "n_frames": len(frames),
        "n_live": phases["live"],
        "n_planted": phases["planted"],
        "n_round_end": phases["round_end"],
        "n_scored": len(scored),
        "scored_s": round(len(scored) / 2, 1),
        "max_gap_s": round(max_gap, 2),
        "drop_reason": "",
        "flags": flags,
    }


def _check_scores(rows: list[dict]) -> None:
    """Add score / round-number flags to kept rounds, in file order."""
    kept = [r for r in rows if not r["drop_reason"]]
    team_score: dict[str, int] = {}
    prev_num = None
    for i, r in enumerate(kept):
        expected = (team_score.get(r["ctTeam"], r["ctScore"]),
                    team_score.get(r["tTeam"], r["tScore"]))
        ct_won = r["winningSide"] == "CT"
        adds_one = (r["endCTScore"] - r["ctScore"], r["endTScore"] - r["tScore"]) == \
                   ((1, 0) if ct_won else (0, 1))
        if (r["ctScore"], r["tScore"]) != expected or not adds_one:
            r["flags"].append("score_mismatch")
        if i == 0 and r["roundNum"] != 1:
            r["flags"].append("starts_late")
        if prev_num is not None and r["roundNum"] != prev_num + 1:
            r["flags"].append("roundnum_gap")
        team_score[r["ctTeam"]] = r["endCTScore"]
        team_score[r["tTeam"]] = r["endTScore"]
        prev_num = r["roundNum"]


def clean_demo(demo: Demo) -> tuple[list[dict], list[dict]]:
    """Return (kept raw rounds, round-table rows for every round)."""
    rows = [_round_row(rnd, demo.meta) for rnd in demo.rounds]

    for r in rows:
        if r["isWarmup"]:
            r["drop_reason"] = "warmup"
        elif r["winningSide"] not in ("CT", "T"):
            r["drop_reason"] = "no_winner"
        elif r["n_scored"] < MIN_SCORED_FRAMES:
            r["drop_reason"] = "too_few_frames"

    last_index = {}
    for i, r in enumerate(rows):
        if not r["drop_reason"]:
            last_index[r["roundNum"]] = i
    for i, r in enumerate(rows):
        if not r["drop_reason"] and last_index[r["roundNum"]] != i:
            r["drop_reason"] = "restarted"

    _check_scores(rows)
    for r in rows:
        r["flags"] = ",".join(r["flags"])
    kept = [rnd for rnd, r in zip(demo.rounds, rows) if not r["drop_reason"]]
    return kept, rows


def round_table_for(path: str | Path) -> list[dict]:
    """Round-table rows for one demo file (picklable, for process pools)."""
    return clean_demo(load_demo(path))[1]


def build_round_table(paths: list[Path], workers: int = 1) -> pd.DataFrame:
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tables = list(pool.map(round_table_for, paths))
    else:
        tables = [round_table_for(p) for p in paths]
    return pd.DataFrame([row for t in tables for row in t])


# ---------------------------------------------------------------- report

def report(table: pd.DataFrame) -> None:
    kept = table[table.drop_reason == ""]
    print(f"demos: {table.demoId.nunique()}   matches: {table.matchId.nunique()}   "
          f"rounds: {len(table)}   kept: {len(kept)}   dropped: {len(table) - len(kept)}")

    print("\nDrops by reason:")
    drops = table[table.drop_reason != ""].drop_reason.value_counts()
    print(drops.to_string() if len(drops) else "  none")

    print("\nFlags on kept rounds:")
    flags = Counter(f for s in kept["flags"] for f in s.split(",") if f)  # not .flags: pandas attribute
    print("\n".join(f"  {k:16s} {v}" for k, v in flags.most_common()) or "  none")

    print("\nPer demo:")
    per_demo = table.groupby(["subset", "demoId"], sort=False).agg(
        rounds=("roundNum", "size"),
        kept=("drop_reason", lambda s: (s == "").sum()),
        ct_win=("winningSide", lambda s: (s == "CT").mean()),
    )
    per_demo.index = [f"{s}/{d[:8]}" for s, d in per_demo.index]
    print(per_demo.round(2).to_string())

    print("\nKept rounds:")
    print(f"  CT win rate        {(kept.winningSide == 'CT').mean():.3f}")
    print(f"  planted            {kept.planted.mean():.3f}")
    print(f"  scored frames      median {kept.n_scored.median():.0f}, "
          f"range {kept.n_scored.min()}-{kept.n_scored.max()}, total {kept.n_scored.sum():,}")
    print(f"  frames by phase    live {kept.n_live.sum():,}, planted {kept.n_planted.sum():,}, "
          f"round_end {kept.n_round_end.sum():,} (excluded)")
    print(f"  overtime rounds    {(kept.roundNum > 30).sum()}")
    print(f"  max frame gap      {kept.max_gap_s.max():.2f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="every downloaded demo (default: Stage A's 5)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None, help="CSV path for the round table")
    args = parser.parse_args()

    paths = demo_paths() if args.all else stage_a_paths()
    print(f"{len(paths)} demo files", file=sys.stderr)
    table = build_round_table(paths, workers=args.workers)

    out = args.out or PROCESSED_DIR / ("round_table_all.csv" if args.all else "round_table_stage_a.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    report(table)
    print(f"\nround table -> {out}")


if __name__ == "__main__":
    main()
