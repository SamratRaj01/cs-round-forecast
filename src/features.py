"""Per-frame features, round context and hand-made history features.

Builds one table with a row per frame of every kept round:

    keys      matchId, demoId, subset, split, round_key, roundNum, frame_idx, tick
    target    y            the round's result (1 = CT won), broadcast to every frame
    masks     phase        live / planted / round_end
              scored       phase != round_end; the only frames used in loss and metrics
    features  FRAME_FEATURES, CONTEXT_FEATURES, HISTORY_FEATURES, POSITION_FEATURES,
              CONTACT_FEATURES (lists below)

Models pick feature groups:
    Model 1 (snapshot)          FRAME_FEATURES + CONTEXT_FEATURES
    Model 2 (snapshot+history)  + HISTORY_FEATURES
    Model 3 (GRU / LSTM)        FRAME_FEATURES + CONTEXT_FEATURES, as a sequence
    E6 (any model)              + POSITION_FEATURES (current frame only, like FRAME_FEATURES)
    hybrid_contact (and twin)   + POSITION_FEATURES + CONTACT_FEATURES (current frame only)

Position features need the bomb-site centres, which are the median plant positions
of the TRAINING split only (cached in data/processed/sites_<map>.json).

Everything at frame t uses only the frame itself, round-start information and
events with tick <= the frame's tick, so every feature is causal. No scaling
happens here: scalers are fit on the training split later.

    python -m src.features --map inferno
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean import clean_demo, frame_phase, is_planted, round_label
from src.load import demo_paths, load_demo
from src.split import SPLIT_CSV

PROCESSED_DIR = Path("data/processed")
ROUND_CLOCK_S = 115.0   # 1:55; serverVars.roundTime is broken (schema.md)
BOMB_CLOCK_S = 40.0

TEAM_STATS = ("alive", "hp", "armor", "helmets", "eq_val", "utility")
FRAME_FEATURES = [
    "t_round",              # seconds since freeze end
    "clock_left",           # round clock before a plant, bomb clock after
    "planted", "site_a", "site_b",
    "bomb_carrier_alive",   # an alive T holds the bomb
    "carrier_in_bombzone",  # ... and stands in a bomb zone (flag is carrier-only)
    "smokes", "fires",
    *[f"{side}_{stat}" for side in ("ct", "t") for stat in TEAM_STATS],
    "ct_defuse_kits",
]
CONTEXT_FEATURES = [
    "round_num", "ct_score", "t_score", "second_half", "overtime",
    "ct_eq_start", "t_eq_start",   # *FreezeTimeEndEqVal (after buying)
]
HISTORY_FEATURES = [
    "ct_dhp_2s", "t_dhp_2s", "ct_dhp_5s", "t_dhp_5s",
    "ct_dalive_5s", "t_dalive_5s",
    "s_since_kill", "s_since_damage",
    "ct_deaths_10s", "t_deaths_10s",
    "ct_nades_thrown", "t_nades_thrown",
]
POSITION_STATS = ("dist_a_min", "dist_a_mean", "dist_b_min", "dist_b_mean",   # game units, 3D
                  "near_a", "near_b",      # alive players within NEAR_SITE_RADIUS of the site centre
                  "spread",                # mean distance to the team's centroid
                  "speed",                 # mean horizontal speed
                  "spotted")               # players currently seen by at least one enemy
POSITION_FEATURES = [*[f"{side}_{stat}" for side in ("ct", "t") for stat in POSITION_STATS],
                     "bomb_dist_a", "bomb_dist_b"]
NEAR_SITE_RADIUS = 1000.0   # decisions.md 2026-12-03: ~2.3 CT near A, ~1.5 near B at 25-30 s on Inferno
CONTACT_FEATURES = [        # the teams relative to each other and to the bomb (decisions.md 2026-12-16)
    "enemy_dist_min",                           # closest CT-T pair, 3D, through walls
    "ct_enemy_dist_mean", "t_enemy_dist_mean",  # mean distance to the nearest enemy
    "ct_near_enemy", "t_near_enemy",            # players within NEAR_ENEMY_RADIUS of an enemy
    "ct_facing", "t_facing",                    # players looking within FACING_DEG of their nearest enemy
    "ct_bomb_dist", "t_bomb_dist",              # closest player to the bomb
]
NEAR_ENEMY_RADIUS = 1000.0
FACING_DEG = 15.0           # horizontal angle only
MAX_DIST = 5000.0           # cap for contact distances; also the value when a side has nobody alive
ALL_FEATURES = FRAME_FEATURES + CONTEXT_FEATURES + HISTORY_FEATURES + POSITION_FEATURES + CONTACT_FEATURES


def _team_stats(team: dict) -> tuple:
    """Alive-only sums. Dead players keep equipmentValue, so they are skipped."""
    alive = hp = armor = helmets = eq_val = kits = carrier = in_zone = 0
    for p in team["players"] or []:
        if not p["isAlive"]:
            continue
        alive += 1
        hp += p["hp"]
        armor += p["armor"]
        helmets += bool(p["hasHelmet"])
        eq_val += p["equipmentValue"]
        kits += bool(p["hasDefuse"])
        if p["hasBomb"]:
            carrier = 1
            in_zone = max(in_zone, int(bool(p["isInBombZone"])))
    return alive, hp, armor, helmets, eq_val, team["totalUtility"] or 0, kits, carrier, in_zone


def _team_positions(team: dict, a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Position summaries over alive players; all zeros if nobody is alive (the alive count says so)."""
    alive = [p for p in team["players"] or [] if p["isAlive"]]
    if not alive:
        return dict.fromkeys(POSITION_STATS, 0.0)
    pos = np.array([[p["x"], p["y"], p["z"]] for p in alive], dtype=np.float64)
    da, db = np.linalg.norm(pos - a, axis=1), np.linalg.norm(pos - b, axis=1)
    speed = [np.hypot(p["velocityX"], p["velocityY"]) for p in alive]
    return {"dist_a_min": da.min(), "dist_a_mean": da.mean(), "dist_b_min": db.min(), "dist_b_mean": db.mean(),
            "near_a": (da < NEAR_SITE_RADIUS).sum(), "near_b": (db < NEAR_SITE_RADIUS).sum(),
            "spread": np.linalg.norm(pos - pos.mean(axis=0), axis=1).mean(),
            "speed": float(np.mean(speed)),
            "spotted": sum(bool(p.get("spotters")) for p in alive)}   # spotters lists enemies only (schema.md)


def _contact(frame: dict, bomb: np.ndarray | None) -> dict[str, float]:
    """CONTACT_FEATURES of one frame, over alive players. `bomb` is its last known position."""
    out = {name: MAX_DIST if "dist" in name else 0.0 for name in CONTACT_FEATURES}
    pos, yaw = {}, {}
    for side in ("ct", "t"):
        alive = [p for p in frame[side]["players"] or [] if p["isAlive"]]
        pos[side] = np.array([[p["x"], p["y"], p["z"]] for p in alive], dtype=np.float64).reshape(-1, 3)
        yaw[side] = np.array([p["viewX"] for p in alive], dtype=np.float64)
        if bomb is not None and alive:
            out[f"{side}_bomb_dist"] = min(np.linalg.norm(pos[side] - bomb, axis=1).min(), MAX_DIST)
    if not len(pos["ct"]) or not len(pos["t"]):
        return out
    dist = np.linalg.norm(pos["ct"][:, None] - pos["t"][None], axis=2)      # CT x T
    out["enemy_dist_min"] = min(dist.min(), MAX_DIST)
    for side, enemy, d in (("ct", "t", dist), ("t", "ct", dist.T)):
        nearest = d.min(axis=1)
        to_enemy = pos[enemy][d.argmin(axis=1)] - pos[side]
        bearing = np.degrees(np.arctan2(to_enemy[:, 1], to_enemy[:, 0]))
        off = np.abs((yaw[side] - bearing + 180) % 360 - 180)               # viewX is yaw, CCW from +x
        out[f"{side}_enemy_dist_mean"] = np.minimum(nearest, MAX_DIST).mean()
        out[f"{side}_near_enemy"] = (nearest < NEAR_ENEMY_RADIUS).sum()
        out[f"{side}_facing"] = (off <= FACING_DEG).sum()
    return out


def _count_upto(event_ticks: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    """Number of events with tick <= each frame tick (event_ticks sorted)."""
    return np.searchsorted(event_ticks, ticks, side="right")


def _lag_index(ticks: np.ndarray, lag_ticks: float) -> np.ndarray:
    """Index of the latest frame at or before tick - lag (first frame if none)."""
    idx = np.searchsorted(ticks, ticks - lag_ticks, side="right") - 1
    return np.clip(idx, 0, None)


def round_features(rnd: dict, tick_rate: float, sites: dict | None = None) -> dict[str, np.ndarray]:
    """Feature columns, phase, scored mask and label for every frame of one round.

    `sites` = {"A": (x, y, z), "B": (x, y, z)}; without it the position group stays zero.
    """
    frames = rnd["frames"]
    n = len(frames)
    ticks = np.array([f["tick"] for f in frames], dtype=np.int64)
    t0 = rnd["freezeTimeEndTick"]
    planted_round = is_planted(rnd)
    plant_tick = rnd["bombPlantTick"] if planted_round else None

    out: dict[str, np.ndarray] = {name: np.zeros(n, dtype=np.float32) for name in ALL_FEATURES}
    phase = np.array([frame_phase(int(t), rnd) for t in ticks], dtype=object)
    planted = phase == "planted"

    # --- per-frame
    t_round = (ticks - t0) / tick_rate
    out["t_round"][:] = t_round
    since_plant = (ticks - plant_tick) / tick_rate if plant_tick is not None else np.zeros(n)
    out["clock_left"][:] = np.where(planted, np.clip(BOMB_CLOCK_S - since_plant, 0, None),
                                    np.clip(ROUND_CLOCK_S - t_round, 0, None))
    out["planted"][:] = planted
    for j, f in enumerate(frames):
        site = f.get("bombsite") or ""
        if planted[j]:
            out["site_a"][j] = site == "A"
            out["site_b"][j] = site == "B"
        out["smokes"][j] = len(f.get("smokes") or [])
        out["fires"][j] = len(f.get("fires") or [])
        for side in ("ct", "t"):
            alive, hp, armor, helmets, eq_val, util, kits, carrier, in_zone = _team_stats(f[side])
            out[f"{side}_alive"][j] = alive
            out[f"{side}_hp"][j] = hp
            out[f"{side}_armor"][j] = armor
            out[f"{side}_helmets"][j] = helmets
            out[f"{side}_eq_val"][j] = eq_val
            out[f"{side}_utility"][j] = util
            if side == "ct":
                out["ct_defuse_kits"][j] = kits
            else:
                out["bomb_carrier_alive"][j] = carrier
                out["carrier_in_bombzone"][j] = in_zone

    # --- positions (current frame only; a missing bomb position carries the last known one forward)
    if sites is not None:
        a, b = np.asarray(sites["A"], dtype=np.float64), np.asarray(sites["B"], dtype=np.float64)
        bomb_a = bomb_b = 0.0
        for j, f in enumerate(frames):
            for side in ("ct", "t"):
                for stat, v in _team_positions(f[side], a, b).items():
                    out[f"{side}_{stat}"][j] = v
            bomb = f.get("bomb")
            if bomb and bomb.get("x") is not None:
                xyz = np.array([bomb["x"], bomb["y"], bomb["z"]], dtype=np.float64)
                bomb_a, bomb_b = np.linalg.norm(xyz - a), np.linalg.norm(xyz - b)
            out["bomb_dist_a"][j], out["bomb_dist_b"][j] = bomb_a, bomb_b

    # --- contact (current frame only; no site centres needed)
    bomb_pos = None
    for j, f in enumerate(frames):
        bomb = f.get("bomb")
        if bomb and bomb.get("x") is not None:
            bomb_pos = np.array([bomb["x"], bomb["y"], bomb["z"]], dtype=np.float64)
        for name, v in _contact(f, bomb_pos).items():
            out[name][j] = v

    # --- round context (known at the first frame)
    num = rnd["roundNum"]
    out["round_num"][:] = num
    out["ct_score"][:] = rnd["ctScore"]
    out["t_score"][:] = rnd["tScore"]
    out["second_half"][:] = 16 <= num <= 30
    out["overtime"][:] = num > 30
    # The parser reports 0 in a few last-of-map rounds where players later left
    # the server; fall back to the first frame's alive equipment (known at frame 1).
    for side, key in (("ct", "ctFreezeTimeEndEqVal"), ("t", "tFreezeTimeEndEqVal")):
        start = rnd[key] or 0
        out[f"{side}_eq_start"][:] = start if start > 0 else out[f"{side}_eq_val"][0]

    # --- history (frames and events up to the current tick only)
    for lag_s, tag in ((2, "2s"), (5, "5s")):
        idx = _lag_index(ticks, lag_s * tick_rate)
        for side in ("ct", "t"):
            out[f"{side}_dhp_{tag}"][:] = out[f"{side}_hp"] - out[f"{side}_hp"][idx]
            if tag == "5s":
                out[f"{side}_dalive_5s"][:] = out[f"{side}_alive"] - out[f"{side}_alive"][idx]

    kills = sorted(rnd.get("kills") or [], key=lambda k: k["tick"])
    kill_ticks = np.array([k["tick"] for k in kills], dtype=np.int64)
    damage_ticks = np.sort(np.array([d["tick"] for d in rnd.get("damages") or []], dtype=np.int64))
    for name, ev in (("s_since_kill", kill_ticks), ("s_since_damage", damage_ticks)):
        count = _count_upto(ev, ticks)
        last = np.where(count > 0, ev[np.clip(count - 1, 0, None)] if len(ev) else t0, t0)
        out[name][:] = (ticks - np.maximum(last, t0)) / tick_rate

    window = 10 * tick_rate
    for side, label in (("ct", "CT"), ("t", "T")):
        deaths = np.array([k["tick"] for k in kills if k.get("victimSide") == label], dtype=np.int64)
        out[f"{side}_deaths_10s"][:] = _count_upto(deaths, ticks) - _count_upto(deaths, ticks - window)
        nades = np.sort(np.array([g["throwTick"] for g in rnd.get("grenades") or []
                                  if g.get("throwerSide") == label], dtype=np.int64))
        out[f"{side}_nades_thrown"][:] = _count_upto(nades, ticks)

    out["tick"] = ticks
    out["frame_idx"] = np.arange(n, dtype=np.int32)
    out["phase"] = phase
    out["scored"] = phase != "round_end"
    out["y"] = np.full(n, round_label(rnd), dtype=np.int8)
    return out


def demo_plants(path: str | Path, map_name: str | None = None) -> list[tuple]:
    """(matchId, site, x, y, z) of every bomb plant in one demo."""
    demo = load_demo(path)
    if map_name and demo.meta["mapName"] != map_name:
        return []
    return [(demo.meta["matchId"], e["bombSite"], e["playerX"], e["playerY"], e["playerZ"])
            for rnd in demo.rounds for e in rnd.get("bombEvents") or [] if e["bombAction"] == "plant"]


def _demo_plants_job(args: tuple) -> list[tuple]:
    return demo_plants(*args)


def site_centres(map_name: str, workers: int, train_ids: set[str]) -> dict:
    """Median plant position per site over TRAINING matches only, plus how spread the plants are."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for part in pool.map(_demo_plants_job, [(p, map_name) for p in demo_paths()]) for r in part]
    plants = pd.DataFrame(rows, columns=["matchId", "site", "x", "y", "z"])
    plants = plants[plants.matchId.isin(train_ids)]
    out = {"map": map_name, "source": "median plant position, training split only",
           "n_train_matches": int(plants.matchId.nunique()), "near_site_radius": NEAR_SITE_RADIUS}
    for site in ("A", "B"):
        g = plants[plants.site == site][["x", "y", "z"]]
        c = g.median()
        out[site] = [float(c.x), float(c.y), float(c.z)]
        out[f"{site}_n_plants"] = len(g)
        out[f"{site}_plant_dist_p99"] = float(np.percentile(np.linalg.norm(g - c, axis=1), 99))
    return out


def demo_frames(path: str | Path, split_of: dict[str, str] | None = None,
                map_name: str | None = None, sites: dict | None = None) -> pd.DataFrame:
    demo = load_demo(path)
    meta = demo.meta
    if map_name and meta["mapName"] != map_name:
        return pd.DataFrame()
    kept, _ = clean_demo(demo)
    parts = []
    for rnd in kept:
        cols = round_features(rnd, meta["tickRate"], sites)
        df = pd.DataFrame(cols)
        df.insert(0, "roundNum", rnd["roundNum"])
        df.insert(0, "round_key", f"{meta['demoId']}_{rnd['roundNum']:02d}")
        df.insert(0, "split", (split_of or {}).get(meta["matchId"], ""))
        df.insert(0, "subset", meta["subset"])
        df.insert(0, "demoId", meta["demoId"])
        df.insert(0, "matchId", meta["matchId"])
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _demo_frames_job(args: tuple) -> pd.DataFrame:
    return demo_frames(*args)


def build(map_name: str, workers: int, sites: dict) -> pd.DataFrame:
    split = pd.read_csv(SPLIT_CSV)
    split_of = dict(zip(split.matchId, split.split))
    paths = demo_paths()
    jobs = [(p, split_of, map_name, sites) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_demo_frames_job, jobs))
    frames = pd.concat([p for p in parts if len(p)], ignore_index=True)
    for col in ("matchId", "demoId", "subset", "split", "round_key", "phase"):
        frames[col] = frames[col].astype("category")
    return frames


def report(frames: pd.DataFrame) -> None:
    print("rows by split (all frames / scored frames / rounds):")
    g = frames.groupby("split", observed=True)
    print(pd.DataFrame({"frames": g.size(), "scored": g.scored.sum(),
                        "rounds": g.round_key.nunique()}).to_string())
    bad = ~np.isfinite(frames[ALL_FEATURES].to_numpy(dtype=np.float64))
    print(f"\nnon-finite feature values: {int(bad.sum())}")
    unassigned = (frames.split == "").sum() if "" in frames.split.cat.categories else 0
    print(f"frames without a split: {unassigned}")

    train = frames[(frames.split == "train") & frames.scored]
    print(f"\nfeature ranges on TRAIN scored frames ({len(train):,}):")
    desc = train[ALL_FEATURES].describe(percentiles=[0.5]).T[["min", "50%", "max", "mean"]]
    desc["group"] = (["frame"] * len(FRAME_FEATURES) + ["context"] * len(CONTEXT_FEATURES)
                     + ["history"] * len(HISTORY_FEATURES) + ["position"] * len(POSITION_FEATURES)
                     + ["contact"] * len(CONTACT_FEATURES))
    print(desc.round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", default="inferno")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    map_name = args.map if args.map.startswith("de_") else f"de_{args.map}"

    short = args.map.removeprefix("de_")
    split = pd.read_csv(SPLIT_CSV)
    sites = site_centres(map_name, args.workers, set(split[split.split == "train"].matchId))
    (PROCESSED_DIR / f"sites_{short}.json").write_text(json.dumps(sites, indent=2))
    print(f"site centres (training plants): A {np.round(sites['A'])} ({sites['A_n_plants']} plants), "
          f"B {np.round(sites['B'])} ({sites['B_n_plants']} plants)")

    frames = build(map_name, args.workers, sites)
    out = PROCESSED_DIR / f"frames_{short}.parquet"
    frames.to_parquet(out, index=False)
    (PROCESSED_DIR / f"features_{args.map.removeprefix('de_')}.json").write_text(json.dumps({
        "map": map_name, "rows": len(frames), "scored": int(frames.scored.sum()),
        "rounds": int(frames.round_key.nunique()), "matches": int(frames.matchId.nunique()),
        "frame_features": FRAME_FEATURES, "context_features": CONTEXT_FEATURES,
        "history_features": HISTORY_FEATURES, "position_features": POSITION_FEATURES,
        "contact_features": CONTACT_FEATURES,
        "sites": sites,
    }, indent=2))
    pd.set_option("display.width", 200)
    report(frames)
    print(f"\nframes -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
