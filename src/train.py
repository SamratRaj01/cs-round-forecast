"""Train a model from a YAML config and save its predictions.

    python -m src.train --config configs/constant.yaml
    python -m src.train --config configs/lgbm_snapshot.yaml
    python -m src.train --config configs/gru.yaml            # also mlp_snapshot.yaml, lstm.yaml
    python -m src.train --config configs/gru.yaml --resume   # rnn: keep the run dir, skip grid configs in tuning.csv
    python -m src.train --config configs/hybrid.yaml         # Model 4: GRU over positions + feed-forward (hybrid_twin.yaml)

rnn cells: gru, lstm, mlp (SequenceModel); hybrid_gru, hybrid_mlp (HybridModel; rnn.memory_features names the
feature groups the memory branch sees). rnn.device: cpu (default), cuda or auto.

Writes results/metrics/<run_name>/:
    config.yaml           the config as run, plus the chosen hyperparameters
    run_info.json         seeds, environment, timings, per-seed validation scores (+ scaler for rnn)
    tuning.csv            grid results on validation
    feature_importance.csv   (LightGBM)
    history.csv           per-epoch train loss and val round-weighted log loss (rnn)
    checkpoints/seed<k>.pt   best weights per seed (rnn; gitignored)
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
from src.features import CONTACT_FEATURES, CONTEXT_FEATURES, FRAME_FEATURES, HISTORY_FEATURES, POSITION_FEATURES
from src.utils import environment, set_seeds

FEATURE_GROUPS = {"frame": FRAME_FEATURES, "context": CONTEXT_FEATURES, "history": HISTORY_FEATURES,
                  "position": POSITION_FEATURES, "contact": CONTACT_FEATURES}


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
    from src.models.baselines import ConstantModel

    model = ConstantModel().fit(data["train"])
    info["constant_p"] = model.p_
    info["train_round_ct_rate"] = float(data["train"].groupby("round_key").y.first().mean())
    return {seed: {s: model.predict(data[s]) for s in ("val", "test")} for seed in cfg["seeds"]}


def run_lgbm(cfg: dict, data: dict, features: list[str], info: dict, out_dir: Path) -> dict[int, dict[str, np.ndarray]]:
    # imported here, not at the top: an rnn run must never load LightGBM's libomp before torch's (macOS segfault)
    from src.models.baselines import lgb_datasets, predict_lgbm, train_lgbm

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


def pending_combos(combos: list[tuple], names: list[str], done: pd.DataFrame | None) -> list[tuple[int, tuple]]:
    """(1-based index, values) of the grid configs not already in `done` (a partial tuning.csv)."""
    if done is None or done.empty:
        return list(enumerate(combos, 1))
    finished = {tuple(float(v) for v in row) for row in done[names].itertuples(index=False)}
    return [(i, c) for i, c in enumerate(combos, 1) if tuple(float(v) for v in c) not in finished]


def match_chunks(x, y, mask, size: int):
    """Consecutive pieces of a batch of matches, `size` frames each."""
    for i in range(0, x.shape[1], size):
        yield x[:, i:i + size], y[:, i:i + size], mask[:, i:i + size]


def _train_matches(model, loader, opt, rc: dict, device: str) -> tuple[float, float]:
    """One epoch of the cross-round GRU: the state runs through the match, gradients stay within a chunk."""
    import torch

    total, frames = 0.0, 0.0
    for x, y, mask, _ in loader:
        state = None                                         # every match starts from zero
        for xc, yc, mc in match_chunks(x, y, mask, rc["chunk"]):
            xc, yc, mc = xc.to(device), yc.to(device), mc.to(device)
            logits, state = model.step(xc, state)
            state = state.detach()
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, yc, reduction="none") * mc).sum()
            opt.zero_grad()
            # fixed denominator: the last chunks hold few matches and should not count as much as full ones
            (loss / (rc["batch_size"] * rc["chunk"])).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), rc["clip"])
            opt.step()
            total += loss.item()
            frames += mc.sum().item()
    return total, frames


def _rnn_predict(model, ds, batch_size: int = 256, device: str = "cpu") -> np.ndarray:
    """Flattened probabilities in dataset order (round_key, frame_idx), for rounds or whole matches."""
    import torch
    from src.dataset import MatchSequences, collate, collate_matches

    if isinstance(ds, MatchSequences):
        collate, batch_size = collate_matches, min(batch_size, 32)

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ds), batch_size):
            x, _, mask, lengths = collate([ds[j] for j in range(i, min(i + batch_size, len(ds)))])
            p = torch.sigmoid(model(x.to(device))).cpu()
            out.extend(p[b, :lengths[b]].numpy() for b in range(len(lengths)))
    return np.concatenate(out).astype(np.float64)


def build_model(cell: str, hp: dict, rc: dict, features: list[str]):
    """SequenceModel for gru / lstm / mlp; HybridModel for hybrid_gru / hybrid_mlp (its twin)."""
    from src.models.recurrent import HybridModel, SequenceModel

    if cell.startswith("hybrid_"):
        memory = set(feature_list(rc["memory_features"]))
        idx = [i for i, f in enumerate(features) if f in memory]
        if len(idx) != len(memory):
            raise ValueError(f"memory features missing from the model's features: {sorted(memory - set(features))}")
        return HybridModel(len(features), idx, memory_cell=cell.removeprefix("hybrid_"), hidden=hp["hidden"],
                           layers=hp["layers"], dropout=hp["dropout"], proj=rc["proj"])
    return SequenceModel(len(features), cell=cell, hidden=hp["hidden"], layers=hp["layers"],
                         dropout=hp["dropout"], proj=rc["proj"])


def train_rnn(ds: dict, cell: str, hp: dict, rc: dict, seed: int, features: list[str], log_prefix: str = ""):
    """One model: Adam, masked BCE, clipping, early stopping on val round-weighted log loss."""
    import copy

    import torch
    from src.dataset import MatchSequences, collate, collate_matches
    from src.evaluate import frame_logloss
    from src.models.recurrent import masked_bce

    set_seeds(seed)
    device = rc.get("device", "cpu")
    model = build_model(cell, hp, rc, features).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=rc["lr"])
    by_match = isinstance(ds["train"], MatchSequences)
    loader = torch.utils.data.DataLoader(ds["train"], batch_size=rc["batch_size"], shuffle=True,
                                         collate_fn=collate_matches if by_match else collate,
                                         generator=torch.Generator().manual_seed(seed))
    yv, rid = ds["val"].frame_y, ds["val"].frame_round
    round_len = np.bincount(rid)

    best, best_state, best_epoch, history, t0 = np.inf, None, 0, [], time.time()
    for epoch in range(1, rc["max_epochs"] + 1):
        model.train()
        total, frames = _train_matches(model, loader, opt, rc, device) if by_match else (0.0, 0)
        for x, y, mask, _ in () if by_match else loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            loss = masked_bce(model(x), y, mask)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), rc["clip"])
            opt.step()
            total += loss.item() * mask.sum().item()
            frames += mask.sum().item()
        pv = _rnn_predict(model, ds["val"], device=device)
        per_round = np.bincount(rid, weights=frame_logloss(yv, pv), minlength=len(round_len)) / round_len
        val_rw = float(per_round.mean())   # round-weighted log loss, the headline metric
        history.append({"epoch": epoch, "train_loss": total / frames, "val_rw_logloss": val_rw})
        if val_rw < best - 1e-6:
            best, best_state, best_epoch = val_rw, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= rc["patience"]:
            break
    model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch, "epochs_run": epoch, "val_rw_logloss": best,
            "seconds": round(time.time() - t0, 1)}
    print(f"  {log_prefix}{hp} seed {seed} -> val rw logloss {best:.4f} @ epoch {best_epoch}/{epoch} "
          f"({info['seconds']} s)", flush=True)
    return model, info, history


def setup_device(rc: dict) -> dict:
    """Resolve rc["device"], make cuda deterministic, set the thread count. Returns what to record in run_info."""
    import torch

    info = {}
    if rc.get("device", "cpu") == "auto":
        rc["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if rc.get("device", "cpu") == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS (set before first use)
        if not torch.cuda.is_available():
            raise SystemExit("rnn.device is cuda but no GPU is visible")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        info["gpu"] = torch.cuda.get_device_name(0)
    info["device"] = rc.get("device", "cpu")
    torch.set_num_threads(rc.get("threads", 4))
    info["num_threads"] = torch.get_num_threads()
    return info


def run_rnn(cfg: dict, data: dict, features: list[str], info: dict, out_dir: Path,
            resume: bool = False) -> dict[int, dict[str, np.ndarray]]:
    import torch
    from src.dataset import Scaler, make_sequences

    rc = dict(cfg["rnn"])
    info.update(setup_device(rc))
    scaler = Scaler.fit(data["train"], features)            # training frames only
    info["scaler"] = scaler.to_dict()
    ds = {s: make_sequences(data[s], scaler, rc) for s in ("train", "val", "test")}
    for s in ("val", "test"):                                 # prediction order == data order
        assert ds[s].frame_order.reset_index(drop=True).equals(data[s][["round_key", "frame_idx"]])

    fixed = dict(rc.get("fixed", {}))
    grid = rc.get("grid") or {}
    histories = []
    if grid:
        names = list(grid)
        combos = list(itertools.product(*(grid[n] for n in names)))
        # each config re-seeds itself (set_seeds in train_rnn), so configs finished before a crash stay valid
        done = None
        if resume and (out_dir / "tuning.csv").exists():
            done = pd.read_csv(out_dir / "tuning.csv")
            assert set(names) <= set(done.columns), f"tuning.csv columns {list(done.columns)} do not match grid {names}"
        if resume and (out_dir / "history.csv").exists():
            histories = pd.read_csv(out_dir / "history.csv").to_dict("records")
        rows = [] if done is None else done.to_dict("records")
        todo = pending_combos(combos, names, done)
        if done is not None:
            print(f"resuming: {len(combos) - len(todo)} of {len(combos)} configs already in tuning.csv", flush=True)
            info["tuning_resumed_configs"] = len(combos) - len(todo)
        for i, values in todo:
            hp = {**fixed, **dict(zip(names, values))}
            _, r, hist = train_rnn(ds, cfg["cell"], hp, rc, rc["tune_seed"], features, f"[{i:2d}/{len(combos)}] ")
            rows.append({**dict(zip(names, values)), **r})
            histories += [{"stage": "tune", **dict(zip(names, values)), **h} for h in hist]
            pd.DataFrame(rows).to_csv(out_dir / "tuning.csv", index=False)   # partial results survive a crash
            pd.DataFrame(histories).to_csv(out_dir / "history.csv", index=False)
        assert len(rows) == len(combos), f"{len(rows)} tuning rows for {len(combos)} configs"
        tuning = pd.DataFrame(rows).sort_values("val_rw_logloss").reset_index(drop=True)
        tuning.to_csv(out_dir / "tuning.csv", index=False)
        best = {n: (tuning.loc[0, n].item() if hasattr(tuning.loc[0, n], "item") else tuning.loc[0, n]) for n in names}
        info["tuning"] = {"n_configs": len(combos), "seed": rc["tune_seed"], "selected_by": "val round-weighted log loss",
                          "best": best, "best_val_rw_logloss": float(tuning.loc[0, "val_rw_logloss"])}
    else:
        best = {}
    hp = {**fixed, **best}
    info["params"] = hp

    preds, per_seed = {}, {}
    ckpt = out_dir / "checkpoints"
    ckpt.mkdir(exist_ok=True)
    for seed in cfg["seeds"]:
        model, r, hist = train_rnn(ds, cfg["cell"], hp, rc, seed, features, "final ")
        histories += [{"stage": f"seed{seed}", **h} for h in hist]
        torch.save(model.state_dict(), ckpt / f"seed{seed}.pt")
        preds[seed] = {s: _rnn_predict(model, ds[s], device=rc.get("device", "cpu")) for s in ("val", "test")}
        per_seed[seed] = r
    info["per_seed_training"] = per_seed
    pd.DataFrame(histories).to_csv(out_dir / "history.csv", index=False)
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing run directory")
    ap.add_argument("--resume", action="store_true",
                    help="rnn only: keep an interrupted run directory and skip grid configs already in its tuning.csv")
    args = ap.parse_args()
    if args.force and args.resume:
        raise SystemExit("--force and --resume are mutually exclusive")

    cfg = yaml.safe_load(Path(args.config).read_text())
    run = cfg["run_name"]
    out_dir = METRICS_DIR / run
    if args.resume and cfg["model"] != "rnn":
        raise SystemExit("--resume is only supported for rnn runs")
    if out_dir.exists() and not args.resume:
        if not args.force:
            raise SystemExit(f"{out_dir} exists; pass --force to overwrite or --resume to continue")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=args.resume)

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
    elif cfg["model"] == "rnn":
        preds = run_rnn(cfg, data, features, info, out_dir, resume=args.resume)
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
