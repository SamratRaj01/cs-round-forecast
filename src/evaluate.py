"""Metrics, breakdowns, bootstrap and plots for saved predictions.

Every model writes `results/metrics/<run>/predictions.parquet` with one row per
scored val/test frame:

    keys     split, matchId, round_key, frame_idx, t_round, phase, y
    preds    p            the model's prediction, averaged over its seeds
             p_seed<k>    one column per seed

Rules (CLAUDE.md): round-end frames are never scored; every model is scored on
exactly the same frames (checked against the feature table); metrics are
reported per frame and round-weighted (mean within each round, then across
rounds); confidence intervals resample matches.

    python -m src.evaluate --run lgbm_snapshot               # one run, test split
    python -m src.evaluate --compare constant lgbm_snapshot  # paired comparison
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

METRICS_DIR = Path("results/metrics")
FIGURES_DIR = Path("results/figures")
FRAMES_PARQUET = Path("data/processed/frames_inferno.parquet")
KEY_COLS = ["split", "matchId", "round_key", "frame_idx", "t_round", "phase", "y"]

EPS = 1e-7
ECE_BINS = 10
TIME_BUCKET_S = 20
LAST_BUCKET_S = 140          # 140+ s pooled: few rounds last longer
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 0
RANDOM_FRAME_SEED = 0

# same palette as notebooks/01_explore.ipynb
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
MODEL_COLORS = ["#898781", "#eda100", "#1baf7a", "#6250d6", "#2a78d6", "#eb6834"]


# ---------------------------------------------------------------- metrics

def round_weights(round_ids) -> np.ndarray:
    """1 / (frames in the frame's round): each round then counts equally."""
    _, inv, counts = np.unique(np.asarray(round_ids), return_inverse=True, return_counts=True)
    return 1.0 / counts[inv]


def frame_logloss(y, p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(y, p, w, bins: int = ECE_BINS) -> float:
    """Expected calibration error with equal-width bins, weighted by w."""
    b = np.minimum((np.asarray(p) * bins).astype(int), bins - 1)
    w = np.asarray(w, dtype=np.float64) / np.sum(w)
    out = 0.0
    for k in range(bins):
        m = b == k
        wk = w[m].sum()
        if wk > 0:
            out += wk * abs(np.average(y[m], weights=w[m]) - np.average(p[m], weights=w[m]))
    return float(out)


def metrics(y, p, w=None) -> dict[str, float]:
    """Log loss, Brier, ECE, accuracy and AUC, optionally weighted."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=np.float64)
    wn = w / w.sum()
    two_classes = np.unique(y).size == 2
    return {
        "logloss": float(np.sum(wn * frame_logloss(y, p))),
        "brier": float(np.sum(wn * (p - y) ** 2)),
        "ece": ece(y, p, w),
        "accuracy": float(np.sum(wn * ((p >= 0.5) == (y == 1)))),
        "auc": float(roc_auc_score(y, p, sample_weight=w)) if two_classes else float("nan"),
    }


def both_weightings(df: pd.DataFrame, col: str = "p") -> dict:
    return {
        "per_frame": metrics(df.y.values, df[col].values),
        "round_weighted": metrics(df.y.values, df[col].values, round_weights(df.round_key.values)),
        "n_frames": int(len(df)),
        "n_rounds": int(df.round_key.nunique()),
        "n_matches": int(df.matchId.nunique()),
    }


# ---------------------------------------------------------------- breakdowns

def time_bucket(t_round) -> np.ndarray:
    """Start of the 20 s bucket of seconds since freeze end; 140+ pooled."""
    return np.minimum((np.asarray(t_round) // TIME_BUCKET_S) * TIME_BUCKET_S, LAST_BUCKET_S).astype(int)


def breakdown(df: pd.DataFrame, by: str | np.ndarray, col: str = "p", name: str | None = None) -> pd.DataFrame:
    """Metrics per group. Round weights are recomputed inside each group."""
    keys = df[by] if isinstance(by, str) else pd.Series(by, index=df.index, name=name or "group")
    rows = []
    for g, sub in df.groupby(keys, observed=True, sort=True):
        r = both_weightings(sub, col)
        rows.append({
            keys.name: g, "n_frames": r["n_frames"], "n_rounds": r["n_rounds"],
            **{f"rw_{k}": v for k, v in r["round_weighted"].items()},
            **{f"pf_{k}": v for k, v in r["per_frame"].items()},
        })
    return pd.DataFrame(rows)


def random_frame_per_round(df: pd.DataFrame, seed: int = RANDOM_FRAME_SEED) -> pd.DataFrame:
    """One scored frame per round, the same frames for every model (ESTA-paper style)."""
    d = df.sort_values(["round_key", "frame_idx"], kind="stable").reset_index(drop=True)
    sizes = d.groupby("round_key", observed=True, sort=True).size().values
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    u = np.random.default_rng(seed).random(len(sizes))
    return d.iloc[starts + (u * sizes).astype(int)]


# ---------------------------------------------------------------- bootstrap

def _per_match_sums(df: pd.DataFrame, cols: list[str], metric: str, weighting: str):
    """Per-match numerator (K columns) and denominator for a decomposable metric."""
    loss = np.column_stack([
        frame_logloss(df.y.values, df[c].values) if metric == "logloss"
        else (np.clip(df[c].values, EPS, 1 - EPS) - df.y.values) ** 2
        for c in cols
    ])
    frame = pd.DataFrame(loss, columns=cols)
    frame["matchId"] = df.matchId.values
    frame["round_key"] = df.round_key.values
    if weighting == "round":
        per_round = frame.groupby(["matchId", "round_key"], observed=True).mean()
        num = per_round.groupby(level="matchId", observed=True).sum()
        den = per_round.groupby(level="matchId", observed=True).size()
    else:
        num = frame.drop(columns="round_key").groupby("matchId", observed=True).sum()
        den = frame.groupby("matchId", observed=True).size()
    return num[cols].values, den.loc[num.index].values.astype(np.float64)


def bootstrap(df: pd.DataFrame, cols: list[str], metric: str = "logloss", weighting: str = "round",
              B: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED, ref: str | None = None) -> dict:
    """Point estimate and 95% CI per model, resampling matches with replacement.

    With `ref`, also the paired difference (model - ref) for every other model:
    each bootstrap sample uses the same matches for all models.
    """
    num, den = _per_match_sums(df, cols, metric, weighting)
    n = len(den)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=B).astype(np.float64)
    stats = (counts @ num) / (counts @ den)[:, None]
    point = num.sum(0) / den.sum()
    out = {"metric": metric, "weighting": weighting, "B": B, "seed": seed, "n_matches": n, "models": {}}
    for k, c in enumerate(cols):
        lo, hi = np.percentile(stats[:, k], [2.5, 97.5])
        out["models"][c] = {"estimate": float(point[k]), "ci95": [float(lo), float(hi)]}
    if ref is not None:
        r = cols.index(ref)
        out["paired_diff_vs"] = ref
        out["diffs"] = {}
        for k, c in enumerate(cols):
            if k == r:
                continue
            d = stats[:, k] - stats[:, r]
            lo, hi = np.percentile(d, [2.5, 97.5])
            out["diffs"][c] = {"estimate": float(point[k] - point[r]), "ci95": [float(lo), float(hi)],
                               "ci_below_zero": bool(hi < 0)}
    return out


def paired_by_group(df: pd.DataFrame, cols: list[str], by: str | np.ndarray, ref: str, name: str = "group",
                    metric: str = "logloss", weighting: str = "round", B: int = BOOTSTRAP_B,
                    seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """Paired match-bootstrap difference (model - ref) inside each group (time bucket, phase, ...).

    Round weights are recomputed within each group, as in `breakdown`; each group resamples
    its own matches. 95% CIs are per group, not adjusted for looking at several groups.
    """
    keys = df[by] if isinstance(by, str) else pd.Series(by, index=df.index)
    rows = []
    for g, sub in df.groupby(keys, observed=True, sort=True):
        bs = bootstrap(sub, cols, metric, weighting, B=B, seed=seed, ref=ref)
        for model, d in bs["diffs"].items():
            rows.append({name: g, "model": model, "ref": ref, "estimate": d["estimate"],
                         "ci_lo": d["ci95"][0], "ci_hi": d["ci95"][1],
                         "ci_below_zero": d["ci95"][1] < 0, "ci_above_zero": d["ci95"][0] > 0,
                         "n_rounds": int(sub.round_key.nunique()), "n_matches": bs["n_matches"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- frame-set check

def expected_frames(split: str, path: Path = FRAMES_PARQUET) -> pd.DataFrame:
    cols = ["split", "round_key", "frame_idx", "scored"]
    f = pd.read_parquet(path, columns=cols)
    f = f[(f.split == split) & f.scored]
    return f[["round_key", "frame_idx"]].astype({"round_key": str})


def check_frame_set(pred: pd.DataFrame, split: str, expected: pd.DataFrame | None = None) -> None:
    """Raise unless `pred` holds exactly the scored frames of `split`, once each."""
    exp = expected_frames(split) if expected is None else expected
    got = pred[["round_key", "frame_idx"]].astype({"round_key": str})
    if got.duplicated().any():
        raise ValueError(f"{split}: duplicated frames in predictions")
    if len(got) != len(exp):
        raise ValueError(f"{split}: {len(got)} predicted frames, expected {len(exp)}")
    merged = got.merge(exp, how="outer", indicator=True)
    if (merged._merge != "both").any():
        raise ValueError(f"{split}: predicted frames differ from the scored {split} frames")


# ---------------------------------------------------------------- plots

def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=AXIS, labelcolor=INK2)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def reliability_plot(df: pd.DataFrame, cols: dict[str, str], path: Path, title: str) -> None:
    """Observed CT win rate vs. mean prediction in 10 equal-width bins (per frame)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, axh) = plt.subplots(2, 1, figsize=(5.2, 6), height_ratios=[3, 1], sharex=True,
                                  facecolor=SURFACE)
    for a in (ax, axh):
        _style(a)
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    edges = np.linspace(0, 1, ECE_BINS + 1)
    width = 1 / ECE_BINS / (len(cols) + 1)
    for i, (label, col) in enumerate(cols.items()):
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        b = np.minimum((df[col].values * ECE_BINS).astype(int), ECE_BINS - 1)
        g = pd.DataFrame({"b": b, "p": df[col].values, "y": df.y.values}).groupby("b")
        agg = g.agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        ax.plot(agg.p, agg.y, marker="o", markersize=5, color=color, linewidth=2, label=label)
        axh.bar(edges[agg.index] + width * (i + 0.5), agg.n / len(df), width=width, color=color, align="edge")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("observed CT win rate", color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    axh.set_xlabel("predicted P(CT wins)", color=INK2)
    axh.set_ylabel("share of frames", color=INK2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def time_plot(table: pd.DataFrame, path: Path, title: str) -> None:
    """Round-weighted log loss per 20 s bucket, one line per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 3.6), facecolor=SURFACE)
    _style(ax)
    for i, (model, sub) in enumerate(table.groupby("model", sort=False)):
        ax.plot(sub.time_bucket + TIME_BUCKET_S / 2, sub.rw_logloss, marker="o", markersize=5,
                color=MODEL_COLORS[i % len(MODEL_COLORS)], linewidth=2, label=model)
    ax.set_xlabel(f"seconds since freeze end ({TIME_BUCKET_S} s buckets; last = {LAST_BUCKET_S}+)", color=INK2)
    ax.set_ylabel("log loss (round-weighted)", color=INK2)
    ax.set_ylim(bottom=0)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def paired_time_plot(table: pd.DataFrame, path: Path, title: str) -> None:
    """Paired difference (model - ref) per 20 s bucket with 95% CI bars; below 0 = model better."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 3.6), facecolor=SURFACE)
    _style(ax)
    ax.axhline(0, color=AXIS, linewidth=1)
    models = list(dict.fromkeys(table.model))
    for i, model in enumerate(models):
        sub = table[table.model == model]
        x = sub.time_bucket + TIME_BUCKET_S / 2 + (i - (len(models) - 1) / 2) * 2.5
        ax.errorbar(x, sub.estimate, yerr=[sub.estimate - sub.ci_lo, sub.ci_hi - sub.estimate], fmt="o",
                    markersize=5, capsize=3, linewidth=1.5, color=MODEL_COLORS[i % len(MODEL_COLORS)],
                    label=f"{model} − {sub.ref.iloc[0]}")
    ax.set_xlabel(f"seconds since freeze end ({TIME_BUCKET_S} s buckets; last = {LAST_BUCKET_S}+)", color=INK2)
    ax.set_ylabel("Δ log loss (round-weighted)", color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- run-level evaluation

def load_predictions(run: str, split: str) -> pd.DataFrame:
    pred = pd.read_parquet(METRICS_DIR / run / "predictions.parquet")
    pred = pred[pred.split == split].copy()
    for c in ("matchId", "round_key"):
        pred[c] = pred[c].astype(str)
    return pred.sort_values(["round_key", "frame_idx"], kind="stable").reset_index(drop=True)


def evaluate_run(run: str, split: str = "test") -> dict:
    pred = load_predictions(run, split)
    check_frame_set(pred, split)
    seed_cols = sorted(c for c in pred.columns if c.startswith("p_seed"))

    out = {"run": run, "split": split, "seed_mean": both_weightings(pred, "p")}
    per_seed = {c.removeprefix("p_"): both_weightings(pred, c) for c in seed_cols}
    out["per_seed"] = per_seed
    if seed_cols:
        summary = {}
        for w in ("per_frame", "round_weighted"):
            vals = pd.DataFrame([s[w] for s in per_seed.values()])
            summary[w] = {"mean": vals.mean().to_dict(), "std": vals.std(ddof=1).fillna(0).to_dict()}
        out["seed_summary"] = summary
    one = random_frame_per_round(pred)
    out["random_frame_per_round"] = {"seed": RANDOM_FRAME_SEED, "n_frames": int(len(one)),
                                     **metrics(one.y.values, one.p.values)}
    out["bootstrap"] = {
        "round_weighted_logloss": bootstrap(pred, ["p"], "logloss", "round")["models"]["p"],
        "per_frame_logloss": bootstrap(pred, ["p"], "logloss", "frame")["models"]["p"],
        "round_weighted_brier": bootstrap(pred, ["p"], "brier", "round")["models"]["p"],
        "B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "unit": "match",
    }

    run_dir = METRICS_DIR / run
    (run_dir / f"metrics_{split}.json").write_text(json.dumps(out, indent=2))
    breakdown(pred, time_bucket(pred.t_round), name="time_bucket").to_csv(run_dir / f"by_time_{split}.csv", index=False)
    breakdown(pred, "phase").to_csv(run_dir / f"by_phase_{split}.csv", index=False)
    reliability_plot(pred, {run: "p"}, FIGURES_DIR / run / f"reliability_{split}.png",
                     f"Reliability, {run} ({split})")
    return out


def compare_runs(runs: list[str], split: str = "test", ref: str | None = None, name: str | None = None) -> dict:
    """Paired comparison on identical frames: bootstrap diffs, time and phase tables, figures."""
    ref = ref or runs[0]
    base = None
    for run in runs:
        pred = load_predictions(run, split)
        check_frame_set(pred, split)
        cols = pred[KEY_COLS].reset_index(drop=True)
        if base is None:
            base = cols
        elif not base[["round_key", "frame_idx"]].equals(cols[["round_key", "frame_idx"]]):
            raise ValueError(f"{run}: frames differ from {runs[0]}")
        base[run] = pred.p.values
    name = name or "compare_" + "_vs_".join(runs)
    out_dir = METRICS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    out = {"runs": runs, "split": split, "ref": ref,
           "metrics": {r: both_weightings(base, r) for r in runs},
           "bootstrap": {
               "round_weighted_logloss": bootstrap(base, runs, "logloss", "round", ref=ref),
               "per_frame_logloss": bootstrap(base, runs, "logloss", "frame", ref=ref),
               "round_weighted_brier": bootstrap(base, runs, "brier", "round", ref=ref),
           }}
    (out_dir / f"compare_{split}.json").write_text(json.dumps(out, indent=2))

    tb = time_bucket(base.t_round)
    by_time = pd.concat([breakdown(base, tb, r, "time_bucket").assign(model=r) for r in runs])
    by_phase = pd.concat([breakdown(base, "phase", r).assign(model=r) for r in runs])
    by_time.to_csv(out_dir / f"by_time_{split}.csv", index=False)
    by_phase.to_csv(out_dir / f"by_phase_{split}.csv", index=False)
    time_plot(by_time, FIGURES_DIR / name / f"logloss_by_time_{split}.png", f"Log loss through the round ({split})")

    # paired differences vs ref inside each time bucket and phase (H2), match bootstrap
    paired_time = paired_by_group(base, runs, tb, ref, name="time_bucket")
    paired_phase = paired_by_group(base, runs, "phase", ref, name="phase")
    paired_time.to_csv(out_dir / f"paired_by_time_{split}.csv", index=False)
    paired_phase.to_csv(out_dir / f"paired_by_phase_{split}.csv", index=False)
    paired_time_plot(paired_time, FIGURES_DIR / name / f"paired_by_time_{split}.png",
                     f"Paired difference vs {ref} by time ({split})")
    reliability_plot(base, {r: r for r in runs}, FIGURES_DIR / name / f"reliability_{split}.png",
                     f"Reliability ({split})")
    return out


def _print_run(out: dict) -> None:
    sm = out["seed_mean"]
    print(f"{out['run']} · {out['split']}: {sm['n_frames']:,} frames, {sm['n_rounds']} rounds, {sm['n_matches']} matches")
    print(pd.DataFrame({"round_weighted": sm["round_weighted"], "per_frame": sm["per_frame"]}).T.round(4).to_string())
    bs = out["bootstrap"]["round_weighted_logloss"]
    print(f"round-weighted log loss 95% CI (match bootstrap): [{bs['ci95'][0]:.4f}, {bs['ci95'][1]:.4f}]")
    if "seed_summary" in out:
        s = out["seed_summary"]["round_weighted"]
        print(f"across {len(out['per_seed'])} seeds: round-weighted log loss {s['mean']['logloss']:.4f} ± {s['std']['logloss']:.4f}")
    print(f"one random frame per round: log loss {out['random_frame_per_round']['logloss']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--compare", nargs="+")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--ref", help="reference run for paired differences (default: first)")
    args = ap.parse_args()
    if args.run:
        _print_run(evaluate_run(args.run, args.split))
    else:
        out = compare_runs(args.compare, args.split, args.ref)
        rows = {r: {"rw_logloss": m["round_weighted"]["logloss"], "pf_logloss": m["per_frame"]["logloss"],
                    "rw_brier": m["round_weighted"]["brier"], "rw_auc": m["round_weighted"]["auc"],
                    "rw_ece": m["round_weighted"]["ece"]} for r, m in out["metrics"].items()}
        print(pd.DataFrame(rows).T.round(4).to_string())
        for r, d in out["bootstrap"]["round_weighted_logloss"].get("diffs", {}).items():
            print(f"{r} − {out['ref']}: {d['estimate']:+.4f}, 95% CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
