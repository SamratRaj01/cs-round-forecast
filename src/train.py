"""Train a model from a YAML config and save its predictions.

    python -m src.train --config configs/constant.yaml
    python -m src.train --config configs/lgbm_snapshot.yaml

Writes results/metrics/<run_name>/:
    config.yaml           the config as run, plus the chosen hyperparameters
    run_info.json         seeds, environment, timings, per-seed validation scores
    tuning.csv            grid results on validation (LightGBM)
    feature_importance.csv
    predictions.parquet   every scored val/test frame: keys, p_seed<k>, p = seed mean (gitignored)

Then score it with `python -m src.evaluate --run <run_name>`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluate import FRAMES_PARQUET, KEY_COLS, METRICS_DIR, both_weightings
from src.features import CONTEXT_FEATURES, FRAME_FEATURES, HISTORY_FEATURES
from src.models.baselines import ConstantModel, lgb_datasets, predict_lgbm, train_lgbm
from src.utils import environment, set_seeds

FEATURE_GROUPS = {"frame": FRAME_FEATURES, "context": CONTEXT_FEATURES, "history": HISTORY_FEATURES}


def feature_list(groups: list[str]) -> list[str]:
    return [f for g in groups for f in FEATURE_GROUPS[g]]


def load_frames(features: list[str], path: Path = FRAMES_PARQUET) -> dict[str, pd.DataFrame]:
    """Scored frames only (round-end frames never enter loss or metrics), split by match."""
    cols = list(dict.fromkeys(KEY_COLS + ["scored"] + features))
    df = pd.read_parquet(path, columns=cols)
    df = df[df.scored].drop(columns="scored")
    for c in ("split", "matchId", "round_key", "phase"):
        df[c] = df[c].astype(str)
    out = {s: df[df.split == s].sort_values(["round_key", "frame_idx"], kind="stable").reset_index(drop=True)
           for s in ("train", "val", "test")}
    assert not set(out["train"].matchId) & (set(out["val"].matchId) | set(out["test"].matchId))
    return out


def run_constant(cfg: dict, data: dict, info: dict) -> dict[int, dict[str, np.ndarray]]:
    model = ConstantModel().fit(data["train"])
    info["constant_p"] = model.p_
    info["train_round_ct_rate"] = float(data["train"].groupby("round_key").y.first().mean())
    return {seed: {s: model.predict(data[s]) for s in ("val", "test")} for seed in cfg["seeds"]}


def run_lgbm(cfg: dict, data: dict, features: list[str], info: dict, out_dir: Path) -> dict[int, dict[str, np.ndarray]]:
    lc = cfg["lgbm"]
    dtrain, dval = lgb_datasets(data["train"], data["val"], features)
    fixed = dict(lc.get("fixed", {}))

    grid = lc.get("grid") or {}
    if grid:
        names = list(grid)
        rows = []
        combos = list(itertools.product(*(grid[n] for n in names)))
        for i, values in enumerate(combos, 1):
            params = {**fixed, **dict(zip(names, values))}
            _, r = train_lgbm(dtrain, dval, params, lc["tune_seed"], lc["num_boost_round"], lc["early_stopping_rounds"])
            rows.append({**dict(zip(names, values)), **r})
            print(f"  [{i:2d}/{len(combos)}] {dict(zip(names, values))} -> val rw logloss {r['val_rw_logloss']:.4f} "
                  f"@ {r['best_iteration']} it ({r['seconds']} s)", flush=True)
        tuning = pd.DataFrame(rows).sort_values("val_rw_logloss").reset_index(drop=True)
        tuning.to_csv(out_dir / "tuning.csv", index=False)
        best = {n: tuning.loc[0, n] for n in names}
        best = {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()}
        info["tuning"] = {"n_configs": len(combos), "seed": lc["tune_seed"], "selected_by": "val round-weighted log loss",
                          "best": best, "best_val_rw_logloss": float(tuning.loc[0, "val_rw_logloss"])}
    else:
        best = {}
    params = {**fixed, **best}
    info["params"] = params

    preds, importances, per_seed = {}, [], {}
    for seed in cfg["seeds"]:
        set_seeds(seed)
        booster, r = train_lgbm(dtrain, dval, params, seed, lc["num_boost_round"], lc["early_stopping_rounds"])
        preds[seed] = {s: predict_lgbm(booster, data[s], features) for s in ("val", "test")}
        importances.append(pd.Series(booster.feature_importance("gain"), index=features, name=seed))
        per_seed[seed] = r
        print(f"  seed {seed}: val rw logloss {r['val_rw_logloss']:.4f} @ {r['best_iteration']} it ({r['seconds']} s)", flush=True)
    info["per_seed_training"] = per_seed
    imp = pd.concat(importances, axis=1)
    imp = (imp / imp.sum()).assign(mean_share=lambda d: d.mean(axis=1)).sort_values("mean_share", ascending=False)
    imp.to_csv(out_dir / "feature_importance.csv", index_label="feature")
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing run directory")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    run = cfg["run_name"]
    out_dir = METRICS_DIR / run
    if out_dir.exists():
        if not args.force:
            raise SystemExit(f"{out_dir} exists; pass --force to overwrite")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    features = feature_list(cfg["features"])
    t0 = time.time()
    data = load_frames(features)
    info = {"run": run, "config_file": args.config, "seeds": cfg["seeds"], "features": features,
            "n_frames": {s: len(d) for s, d in data.items()},
            "n_rounds": {s: int(d.round_key.nunique()) for s, d in data.items()},
            "n_matches": {s: int(d.matchId.nunique()) for s, d in data.items()},
            "environment": environment(), "num_threads": os.cpu_count()}
    print(f"{run}: {len(features)} features; train/val/test frames "
          f"{info['n_frames']['train']:,} / {info['n_frames']['val']:,} / {info['n_frames']['test']:,}", flush=True)

    if cfg["model"] == "constant":
        preds = run_constant(cfg, data, info)
    elif cfg["model"] == "lgbm":
        preds = run_lgbm(cfg, data, features, info, out_dir)
    else:
        raise SystemExit(f"unknown model {cfg['model']!r}")

    parts = []
    for s in ("val", "test"):
        part = data[s][KEY_COLS].copy()
        for seed in cfg["seeds"]:
            part[f"p_seed{seed}"] = preds[seed][s]
        part["p"] = part[[f"p_seed{seed}" for seed in cfg["seeds"]]].mean(axis=1)
        parts.append(part)
    pred = pd.concat(parts, ignore_index=True)
    pred.to_parquet(out_dir / "predictions.parquet", index=False)

    val = both_weightings(pred[pred.split == "val"], "p")
    info["val_seed_mean"] = val
    info["seconds_total"] = round(time.time() - t0, 1)
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, default=float))
    resolved = {**cfg}
    if "params" in info:
        resolved["resolved_params"] = info["params"]
    (out_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    print(f"val (seed mean): round-weighted log loss {val['round_weighted']['logloss']:.4f}, "
          f"per-frame {val['per_frame']['logloss']:.4f}, AUC {val['round_weighted']['auc']:.4f} "
          f"· {info['seconds_total']} s · {out_dir}")


if __name__ == "__main__":
    main()
