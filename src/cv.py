"""5-fold cross-validation over the train + validation matches (decisions.md 2026-12-16).

    python -m src.cv folds                              # data/processed/cv_folds.csv (fixed; refuses to overwrite)
    python -m src.cv run --model gru [--device cuda]    # one model per process (torch and LightGBM never share one)
    python -m src.cv compare                            # paired comparisons over all six models

For fold k: score the matches of fold k; of the other folds, ~10% of matches are used for early stopping
and the rest for training (and for the scaler). Test matches are dropped right after loading.

`run` writes results/metrics/cv_<model>/: fold<k>.parquet (kept, so an interrupted run resumes),
predictions.parquet (every train + val scored frame once, p = seed mean) and run_info.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluate import KEY_COLS, METRICS_DIR, bootstrap, both_weightings
from src.split import SPLIT_CSV
from src.train import feature_list, load_frames
from src.utils import environment, set_seeds

FOLDS_CSV = Path("data/processed/cv_folds.csv")
CV_CONFIG = Path("configs/cv.yaml")
PAIRS = [   # question, model, reference
    ("memory", "gru", "mlp_snapshot"),
    ("memory", "gru_position_grid", "mlp_position_grid"),
    ("model family", "mlp_snapshot", "lgbm_snapshot"),
    ("model family", "gru", "lgbm_snapshot"),
    ("model family", "mlp_position_grid", "lgbm_position"),
    ("model family", "gru_position_grid", "lgbm_position"),
    ("positions", "lgbm_position", "lgbm_snapshot"),
    ("positions", "mlp_position_grid", "mlp_snapshot"),
    ("positions", "gru_position_grid", "gru"),
]


def make_folds(split: pd.DataFrame, n_folds: int, stop_fraction: float, seed: int) -> pd.DataFrame:
    """One row per train / val match: `fold` (where it is scored) and stop<k> (early stopping in fold k)."""
    m = split[split.split != "test"].sort_values("matchId").reset_index(drop=True)
    if m.matchId.duplicated().any():
        raise ValueError("duplicate matchId")
    rate_bin = m.groupby("subset").ct_rate.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    stratum = m.subset + "_" + rate_bin.astype(int).astype(str)
    rng = np.random.default_rng(seed)
    # shuffle within strata, then deal the matches out one by one, so folds are balanced in size and mix
    order = np.concatenate([rng.permutation(idx) for _, idx in sorted(m.groupby(stratum).groups.items())])
    fold = np.empty(len(m), dtype=int)
    fold[order] = np.arange(len(m)) % n_folds
    out = m[["matchId", "subset", "split"]].assign(stratum=stratum, fold=fold)
    for k in range(n_folds):
        pool = order[fold[order] != k]                      # still grouped by stratum
        step = 1 / stop_fraction
        picks = pool[(np.arange(rng.uniform(0, step), len(pool), step)).astype(int)]
        out[f"stop{k}"] = out.index.isin(picks)
    return out


def fold_parts(frames: pd.DataFrame, folds: pd.DataFrame, k: int) -> dict[str, pd.DataFrame]:
    """train / val (early stopping) / test (held-out fold k), named as src.train expects."""
    held = set(folds.matchId[folds.fold == k])
    stop = set(folds.matchId[folds[f"stop{k}"]])
    fit = set(folds.matchId) - held - stop
    assert not held & stop
    return {name: frames[frames.matchId.isin(ids)].reset_index(drop=True)
            for name, ids in (("train", fit), ("val", stop), ("test", held))}


def fit_predict(cfg: dict, params: dict, parts: dict, features: list[str], seeds: list[int], prefix: str):
    preds, info = {}, {}
    if cfg["model"] == "lgbm":
        from src.models.baselines import lgb_datasets, predict_lgbm, train_lgbm
        lc = cfg["lgbm"]
        dtrain, dval = lgb_datasets(parts["train"], parts["val"], features)
        for seed in seeds:
            set_seeds(seed)
            booster, info[seed] = train_lgbm(dtrain, dval, params, seed, lc["num_boost_round"], lc["early_stopping_rounds"])
            preds[seed] = predict_lgbm(booster, parts["test"], features)
            print(f"  {prefix}seed {seed} -> stop-set rw logloss {info[seed]['val_rw_logloss']:.4f}", flush=True)
        return preds, info
    from src.dataset import Scaler, make_sequences
    from src.train import _rnn_predict, train_rnn
    rc = cfg["rnn"]
    scaler = Scaler.fit(parts["train"], features)
    ds = {s: make_sequences(d, scaler, rc) for s, d in parts.items()}
    assert ds["test"].frame_order.reset_index(drop=True).equals(parts["test"][["round_key", "frame_idx"]])
    for seed in seeds:
        model, info[seed], _ = train_rnn(ds, cfg["cell"], params, rc, seed, features, prefix)
        preds[seed] = _rnn_predict(model, ds["test"], device=rc["device"])
    return preds, info


def run(name: str, device: str) -> None:
    cv = yaml.safe_load(CV_CONFIG.read_text())
    cfg = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
    assert cfg["run_name"] == name
    seeds = cv["seeds"]
    # models outside the planned six use the settings of their own finished grid
    params = cv["models"].get(name) or json.loads((METRICS_DIR / name / "run_info.json").read_text())["params"]
    folds = pd.read_csv(FOLDS_CSV)
    out_dir = METRICS_DIR / f"cv_{name}"
    if (out_dir / "predictions.parquet").exists():
        raise SystemExit(f"{out_dir} is already complete")
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg["model"] == "rnn":
        from src.train import setup_device
        cfg["rnn"]["device"] = device
        setup_device(cfg["rnn"])

    features = feature_list(cfg["features"])
    data = load_frames(features)
    frames = pd.concat([data["train"], data["val"]], ignore_index=True)
    del data                                                # test matches are never used here
    assert set(frames.matchId) == set(folds.matchId)
    frames = frames.sort_values(["round_key", "frame_idx"], kind="stable").reset_index(drop=True)
    t0, infos, outs = time.time(), {}, []
    for k in range(cv["n_folds"]):
        path = out_dir / f"fold{k}.parquet"
        if not path.exists():
            parts = fold_parts(frames, folds, k)
            preds, infos[k] = fit_predict(cfg, params, parts, features, seeds, f"fold {k} ")
            part = parts["test"][KEY_COLS].copy().assign(fold=k)
            for s in seeds:
                part[f"p_seed{s}"] = preds[s]
            part["p"] = part[[f"p_seed{s}" for s in seeds]].mean(axis=1)
            part.to_parquet(path, index=False)
            (out_dir / f"fold{k}.json").write_text(json.dumps(infos[k], default=float))
        outs.append(pd.read_parquet(path))
    pred = pd.concat(outs).sort_values(["round_key", "frame_idx"], kind="stable").reset_index(drop=True)
    if not pred[["round_key", "frame_idx"]].equals(frames[["round_key", "frame_idx"]]):
        raise ValueError("held-out predictions do not cover every train + val frame exactly once")
    score = both_weightings(pred, "p")
    (out_dir / "run_info.json").write_text(json.dumps({
        "run": f"cv_{name}", "params": params, "seeds": seeds, "features": features, "device": device,
        "per_fold": {k: json.loads((out_dir / f"fold{k}.json").read_text()) for k in range(cv["n_folds"])},
        "held_out": score, "seconds_this_session": round(time.time() - t0, 1), "environment": environment()},
        indent=2, default=float))
    pred.to_parquet(out_dir / "predictions.parquet", index=False)
    print(f"cv_{name}: held-out round-weighted log loss {score['round_weighted']['logloss']:.4f} "
          f"({time.time() - t0:.0f} s)", flush=True)


def compare(runs: list[str] | None = None) -> None:
    """The six planned models, or any `runs`, each against the last one."""
    names = runs or list(yaml.safe_load(CV_CONFIG.read_text())["models"])
    pairs_wanted = [("vs. last", n, runs[-1]) for n in runs[:-1]] if runs else PAIRS
    base = None
    for n in names:
        p = pd.read_parquet(METRICS_DIR / f"cv_{n}" / "predictions.parquet")
        if base is None:
            base = p[KEY_COLS + ["fold"]].copy()
        elif not base[["round_key", "frame_idx", "fold"]].equals(p[["round_key", "frame_idx", "fold"]]):
            raise ValueError(f"{n}: frames or folds differ")
        base[n] = p.p.values
    out = METRICS_DIR / ("cv_compare_" + "_vs_".join(runs) if runs else "cv")
    out.mkdir(exist_ok=True)
    ci = bootstrap(base, names, "logloss", "round")["models"]
    rows = []
    for n in names:
        per = [both_weightings(g, n)["round_weighted"]["logloss"] for _, g in base.groupby("fold")]
        m = both_weightings(base, n)["round_weighted"]
        rows.append({"model": n, "rw_logloss": m["logloss"], "ci_lo": ci[n]["ci95"][0], "ci_hi": ci[n]["ci95"][1],
                     "fold_sd": np.std(per, ddof=1), "rw_accuracy": m["accuracy"], "rw_auc": m["auc"], "rw_ece": m["ece"],
                     **{f"fold{k}": v for k, v in enumerate(per)}})
    models = pd.DataFrame(rows)
    models.to_csv(out / "models.csv", index=False)
    rows = []
    for q, m, r in pairs_wanted:
        d = bootstrap(base, [r, m], "logloss", "round", ref=r)["diffs"][m]
        per = [(models.set_index("model").loc[m, f"fold{k}"] - models.set_index("model").loc[r, f"fold{k}"])
               for k in sorted(base.fold.unique())]
        rows.append({"question": q, "model": m, "ref": r, "estimate": d["estimate"], "ci_lo": d["ci95"][0],
                     "ci_hi": d["ci95"][1], "folds_better": int(sum(x < 0 for x in per)),
                     **{f"fold{k}": v for k, v in enumerate(per)}})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(out / "paired.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{base.matchId.nunique()} matches, {base.round_key.nunique()} rounds, {len(base):,} frames")
    print(models.round(4).to_string(index=False))
    print(pairs.round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("folds")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    sub.add_parser("compare").add_argument("--runs", nargs="+", help="cv runs; each is compared with the last")
    a = ap.parse_args()
    if a.cmd == "folds":
        if FOLDS_CSV.exists():
            raise SystemExit(f"{FOLDS_CSV} exists; the folds are fixed")
        cv = yaml.safe_load(CV_CONFIG.read_text())
        f = make_folds(pd.read_csv(SPLIT_CSV), cv["n_folds"], cv["stop_fraction"], cv["fold_seed"])
        f.to_csv(FOLDS_CSV, index=False)
        print(pd.crosstab(f.fold, f.stratum, margins=True))
        print("early-stopping matches per fold:", [int(f[f"stop{k}"].sum()) for k in range(cv["n_folds"])])
    elif a.cmd == "run":
        run(a.model, a.device)
    else:
        compare(a.runs)


if __name__ == "__main__":
    main()
