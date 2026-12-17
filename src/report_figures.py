"""Figures and tables for report/REPORT.md, built from the saved predictions (no retraining).

    python -m src.report_figures

Writes:
    results/metrics/report/model_table_{test,val}.csv   every model: log loss, Brier, ECE, AUC, accuracy, F1
    results/metrics/report/paired_overview.csv          the report's paired comparisons, test and val
    results/metrics/report/case_rounds.csv              which test rounds the case-study figure shows, and why
    results/figures/report/paired_overview.png          paired differences with 95% match-bootstrap CIs
    results/metrics/report/late_rounds.csv              GRU + pos − FFNN + pos by seconds into the round, CV and test
    results/figures/report/late_rounds.png              the same as a chart
    results/metrics/report/round_span.csv               the six CV models' log loss and accuracy by seconds into the round
    results/figures/report/round_span.png               the same as a chart (Part 2 deck)
    results/metrics/report/misses.csv                   where GRU + pos calls the wrong winner (test)
    results/figures/report/misses.png                   the same as bar charts
    results/figures/report/case_rounds.png              p_t for four test rounds, three models

Accuracy and F1 use a 0.5 threshold; F1 treats "CT wins" as the positive class, macro F1 averages
the CT and T classes. Round-weighted versions weight every frame by 1 / (frames in its round).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.evaluate import (AXIS, FIGURES_DIR, FRAMES_PARQUET, INK, INK2, KEY_COLS, METRICS_DIR, MODEL_COLORS, MUTED,
                          SURFACE, _style, bootstrap, breakdown, both_weightings, check_frame_set, load_predictions,
                          paired_by_group, round_weights, time_bucket)

OUT_M = METRICS_DIR / "report"
OUT_F = FIGURES_DIR / "report"

MODELS = {   # run -> label used in the report
    "constant": "Constant",
    "lgbm_snapshot": "LightGBM snapshot",
    "lgbm_history": "LightGBM + history",
    "mlp_snapshot": "FFNN snapshot",
    "gru": "GRU",
    "lstm": "LSTM",
    "lgbm_position": "LightGBM + pos",
    "mlp_position_grid": "FFNN + pos",
    "gru_position_grid": "GRU + pos",
    "lstm_position_grid": "LSTM + pos",
    "hybrid_twin": "Twin FFNN",   # run name kept; same network with the GRU swapped for feed-forward
    "hybrid": "Hybrid",
}

PAIRS = [   # (group, model, reference)
    ("Model family", "gru", "lgbm_snapshot"),            # H1 headline
    ("Model family", "mlp_snapshot", "lgbm_snapshot"),
    ("Model family", "gru_position_grid", "lgbm_position"),
    ("Memory", "gru", "mlp_snapshot"),
    ("Memory", "lstm", "mlp_snapshot"),
    ("Memory", "gru_position_grid", "mlp_position_grid"),
    ("Memory", "lstm_position_grid", "mlp_position_grid"),
    ("Memory", "hybrid", "hybrid_twin"),
    ("Memory", "lgbm_history", "lgbm_snapshot"),
    ("Features", "lgbm_position", "lgbm_snapshot"),
    ("Features", "mlp_position_grid", "mlp_snapshot"),
    ("Features", "gru_position_grid", "gru"),
]


def load_all(split: str) -> pd.DataFrame:
    base = None
    for run in MODELS:
        pred = load_predictions(run, split)
        check_frame_set(pred, split)
        if base is None:
            base = pred.drop(columns=[c for c in pred.columns if c == "p" or c.startswith("p_seed")]).reset_index(drop=True)
        elif not base[["round_key", "frame_idx"]].equals(pred[["round_key", "frame_idx"]].reset_index(drop=True)):
            raise ValueError(f"{run}: frames differ")
        base[run] = pred.p.values
    return base


def model_table(df: pd.DataFrame) -> pd.DataFrame:
    w = round_weights(df.round_key.values)
    rows = []
    for run, label in MODELS.items():
        m = both_weightings(df, run)
        yhat = (df[run].values >= 0.5).astype(int)
        rows.append({
            "run": run, "model": label,
            "rw_logloss": m["round_weighted"]["logloss"], "pf_logloss": m["per_frame"]["logloss"],
            "rw_brier": m["round_weighted"]["brier"], "rw_ece": m["round_weighted"]["ece"],
            "rw_auc": m["round_weighted"]["auc"],
            "rw_accuracy": m["round_weighted"]["accuracy"], "pf_accuracy": m["per_frame"]["accuracy"],
            "rw_f1_ct": f1_score(df.y, yhat, sample_weight=w, zero_division=0),
            "rw_macro_f1": f1_score(df.y, yhat, sample_weight=w, average="macro", zero_division=0),
            "pf_f1_ct": f1_score(df.y, yhat, zero_division=0),
            "pf_macro_f1": f1_score(df.y, yhat, average="macro", zero_division=0),
        })
    return pd.DataFrame(rows)


def paired_overview(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for split, df in data.items():
        for group, model, ref in PAIRS:
            d = bootstrap(df, [ref, model], "logloss", "round", ref=ref)["diffs"][model]
            rows.append({"split": split, "group": group, "model": model, "ref": ref,
                         "label": f"{MODELS[model]} − {MODELS[ref]}", "estimate": d["estimate"],
                         "ci_lo": d["ci95"][0], "ci_hi": d["ci95"][1]})
    return pd.DataFrame(rows)


def plot_paired(tab: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys(tab.label))
    groups = tab.drop_duplicates("label").set_index("label").group
    y, ticks, pos, prev = 0.0, [], {}, None
    for lab in labels:                      # top to bottom, a gap between groups
        if prev is not None and groups[lab] != prev:
            y += 0.6
        pos[lab] = y
        ticks.append(lab)
        prev = groups[lab]
        y += 1
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * y + 1.0), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK2, linewidth=1)
    for split, color, off, face in (("test", MODEL_COLORS[4], -0.15, None), ("val", MODEL_COLORS[2], 0.15, SURFACE)):
        sub = tab[tab.split == split]
        yy = np.array([pos[l] for l in sub.label]) + off
        ax.errorbar(sub.estimate, yy, xerr=[sub.estimate - sub.ci_lo, sub.ci_hi - sub.estimate], fmt="o",
                    color=color, markerfacecolor=face or color, markersize=5, capsize=2.5, linewidth=1.4,
                    label=f"{split} ({'57' if split == 'test' else '27'} matches)")
    ax.set_yticks([pos[l] for l in ticks], ticks, color=INK)
    for g in dict.fromkeys(groups):
        first = min(pos[l] for l in labels if groups[l] == g)
        ax.text(0.01, first - 0.5, g.upper(), transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                color=MUTED, fontsize=8, fontweight="bold")
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(0.005))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.3f}"))
    ax.set_ylim(y - 0.4, -1.1)
    ax.set_xlabel("Δ round-weighted log loss (model − reference); left of 0 = model better", color=INK2)
    ax.set_title("Paired differences with 95% match-bootstrap CIs", loc="left", color=INK, fontsize=11,
                 fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


CASE_MODELS = ["lgbm_position", "mlp_position_grid", "gru_position_grid"]


def pick_cases(df: pd.DataFrame) -> pd.DataFrame:
    """Four test rounds chosen by fixed rules from GRU + pos predictions (no hand-picking)."""
    meta = pd.read_csv("data/processed/round_table_all.csv")
    meta["round_key"] = meta.demoId + "_" + meta.roundNum.map("{:02d}".format)
    alive = pd.read_parquet(FRAMES_PARQUET, columns=["round_key", "frame_idx", "ct_alive", "t_alive"])
    alive["round_key"] = alive.round_key.astype(str)
    d = df.merge(alive, on=["round_key", "frame_idx"], how="left")
    p = d.gru_position_grid
    d["p_winner"] = np.where(d.y == 1, p, 1 - p)
    d["ll"] = -np.log(np.clip(d.p_winner, 1e-7, 1))
    r = d.groupby("round_key").agg(min_p_winner=("p_winner", "min"), ll=("ll", "mean"), n=("ll", "size"),
                                   last_ct=("ct_alive", "last"), last_t=("t_alive", "last"),
                                   planted=("phase", lambda s: (s == "planted").any()))
    r = r.join(meta.set_index("round_key")[["roundEndReason", "roundNum"]])
    r = r[r.n >= 60]                                         # at least 30 s of play
    cases = []
    def add(kind, pool, key_fn, why):
        pool = pool[~pool.index.isin([c["round_key"] for c in cases])]    # each round shown once
        key = key_fn(pool)
        cases.append({"case": kind, "round_key": key, "why": why, **r.loc[key].to_dict()})
    add("Typical", r, lambda x: (x.ll - x.ll.median()).abs().idxmin(), "round log loss closest to the median")
    add("Upset", r, lambda x: x.min_p_winner.idxmin(), "lowest win probability ever given to the eventual winner")
    add("Retake", r[r.roundEndReason == "BombDefused"], lambda x: x.min_p_winner.idxmin(),
        "defused after the plant: lowest CT probability on the way (after the upset)")
    add("Save", r[(r.roundEndReason == "TargetBombed") & (r.last_ct >= 2)], lambda x: x.last_ct.idxmax(),
        "bomb exploded while CTs were still alive (they saved): most CTs alive, first such round")
    return pd.DataFrame(cases), d


def plot_cases(cases: pd.DataFrame, d: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), facecolor=SURFACE, sharey=True)
    for ax, (_, c) in zip(axes.flat, cases.iterrows()):
        _style(ax)
        sub = d[d.round_key == c.round_key]
        t = sub.t_round.values
        if (sub.phase == "planted").any():
            ax.axvspan(sub.t_round[sub.phase == "planted"].min(), t.max(), color=AXIS, alpha=0.25, linewidth=0)
        ax2 = ax.twinx()
        ax2.step(t, sub.ct_alive, where="post", color=MODEL_COLORS[4], alpha=0.35, linewidth=1)
        ax2.step(t, sub.t_alive, where="post", color=MODEL_COLORS[5], alpha=0.35, linewidth=1)
        ax2.set_ylim(0, 10.5)
        ax2.set_yticks([0, 5], ["0", "5"], color=MUTED, fontsize=7)
        for s in ("top", "right", "left", "bottom"):
            ax2.spines[s].set_visible(False)
        for i, m in enumerate(CASE_MODELS):
            ax.plot(t, sub[m], color=[MODEL_COLORS[1], MODEL_COLORS[3], INK][i], linewidth=1.6 if i == 2 else 1.2,
                    label=MODELS[m])
        ax.axhline(0.5, color=AXIS, linewidth=0.8, linestyle=":")
        ax.set_ylim(-0.02, 1.02)
        winner = "CT" if sub.y.iloc[0] == 1 else "T"
        ax.set_title(f"{c.case}: {winner} won ({c.roundEndReason}, round {int(c.roundNum)})", loc="left",
                     color=INK, fontsize=10, fontweight="bold")
        ax.set_xlabel("seconds since freeze end", color=INK2, fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("P(CT wins round)", color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color=MODEL_COLORS[4], alpha=0.5), Line2D([], [], color=MODEL_COLORS[5], alpha=0.5),
          plt.Rectangle((0, 0), 1, 1, color=AXIS, alpha=0.35)]
    l += ["CT alive (right axis)", "T alive (right axis)", "bomb planted"]
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


LATE = ("gru_position_grid", "mlp_position_grid")


def late_table(test: pd.DataFrame) -> pd.DataFrame:
    """GRU + pos − FFNN + pos per 20 s bucket, on the held-out CV predictions and on test."""
    cv = {m: pd.read_parquet(METRICS_DIR / f"cv_{m}" / "predictions.parquet") for m in LATE}
    if not cv[LATE[0]][["round_key", "frame_idx"]].equals(cv[LATE[1]][["round_key", "frame_idx"]]):
        raise ValueError("CV runs cover different frames")
    base = cv[LATE[0]][KEY_COLS].assign(**{m: d.p.values for m, d in cv.items()})
    parts = []
    for name, df in (("cv", base), ("test", test)):
        t = paired_by_group(df, list(LATE), time_bucket(df.t_round), ref=LATE[1], name="bucket")
        parts.append(t[t.model == LATE[0]].assign(data=name))
    return pd.concat(parts, ignore_index=True)


def plot_late(tab: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 4.4), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.axhline(0, color=INK2, linewidth=1)
    cv = tab[tab.data == "cv"].reset_index(drop=True)
    x = np.arange(len(cv))
    ax.axvspan(5.5, 7.5, color=AXIS, alpha=0.25, linewidth=0)
    for data, color, off, face, label in (("cv", MODEL_COLORS[4], -0.12, None, "cross-validation (232 matches)"),
                                          ("test", MODEL_COLORS[2], 0.12, SURFACE, "test (57 matches)")):
        t = tab[tab.data == data]
        ax.errorbar(x + off, t.estimate, yerr=[t.estimate - t.ci_lo, t.ci_hi - t.estimate], fmt="o", color=color,
                    markerfacecolor=face or color, markersize=6, capsize=3, linewidth=1.6, label=label)
    total = cv.n_rounds.max()
    ax.set_xticks(x, [f"{int(b)}–{int(b) + 20}" if b < 140 else "140+" for b in cv.bucket], color=INK)
    for i, n in enumerate(cv.n_rounds):
        ax.text(i, 0.012, f"{100 * n / total:.0f}%", ha="center", color=MUTED, fontsize=8.5)
    ax.text(-0.45, 0.0185, "share of rounds that last this long (CV)", ha="left", color=MUTED, fontsize=8.5,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1})
    ax.text(6.5, -0.093, "GRU better in both", ha="center", color=INK, fontsize=9.5, fontweight="bold")
    ax.set_ylim(-0.098, 0.024)
    ax.set_xlim(-0.5, len(cv) - 0.5)
    ax.set_xlabel("seconds into the round", color=INK2)
    ax.set_ylabel("Δ log loss, GRU + pos − FFNN + pos\n(below 0 = GRU better)", color=INK2)
    ax.set_title("The GRU's clear advantage starts after two minutes", loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


SPAN = {   # run -> (label, color, linestyle): color = model family, dashed = without positions
    "lgbm_snapshot": ("LightGBM", "#E97132", "--"),
    "mlp_snapshot": ("FFNN", "#156082", "--"),
    "gru": ("GRU", "#1F1F1F", "--"),
    "lgbm_position": ("LightGBM + pos", "#E97132", "-"),
    "mlp_position_grid": ("FFNN + pos", "#156082", "-"),
    "gru_position_grid": ("GRU + pos", "#1F1F1F", "-"),
}


def span_table() -> pd.DataFrame:
    """Round-weighted log loss and accuracy per 20 s bucket, on the held-out CV predictions."""
    parts, frames = [], None
    for run in SPAN:
        d = pd.read_parquet(METRICS_DIR / f"cv_{run}" / "predictions.parquet")
        keys = d[["round_key", "frame_idx"]]
        if frames is not None and not keys.equals(frames):
            raise ValueError("CV runs cover different frames")
        frames = keys
        t = breakdown(d, time_bucket(d.t_round), name="bucket")
        parts.append(t[["bucket", "n_rounds", "rw_logloss", "rw_accuracy"]].assign(model=run))
    return pd.concat(parts, ignore_index=True)


def plot_span(tab: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(12.1, 4.5), facecolor=SURFACE)
    ref = tab[tab.model == "lgbm_snapshot"].reset_index(drop=True)
    x = np.arange(len(ref))
    for ax in (a, b):
        _style(ax)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(x, [f"{int(v)}–{int(v) + 20}" if v < 140 else "140+" for v in ref.bucket], color=INK)
        ax.set_xlabel("seconds into the round", color=INK2)
    for run, (label, color, ls) in SPAN.items():
        t = tab[tab.model == run].reset_index(drop=True)
        kw = {"color": color, "linestyle": ls, "linewidth": 1.8, "marker": "o", "markersize": 4, "label": label}
        a.plot(x, t.rw_logloss, **kw)
        b.plot(x, t.rw_logloss - ref.rw_logloss, **kw)
    a.axhline(np.log(2), color=MUTED, linewidth=1, linestyle=":")
    a.text(len(x) - 0.6, np.log(2) - 0.012, "coin flip (0.693)", ha="right", va="top", color=MUTED, fontsize=9)
    a.set_ylim(0, 0.73)
    a.set_ylabel("log loss (lower = better)", color=INK2)
    a.set_title("Average log loss through the round", loc="left", color=INK, fontsize=11, fontweight="bold")
    b.set_ylabel("Δ log loss vs. LightGBM (below 0 = better)", color=INK2)
    b.set_title("Zoomed in: difference from LightGBM", loc="left", color=INK, fontsize=11, fontweight="bold")
    h, lab = a.get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]
    fig.legend([h[i] for i in order], [lab[i] for i in order], frameon=False, loc="lower center", ncol=6, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


MISS_MODEL = "gru_position_grid"
EVEN_EQ = 5000      # starting-equipment gap below which a round counts as even


def miss_table(df: pd.DataFrame) -> pd.DataFrame:
    """Round-weighted error rate, and share of all wrong calls and of total loss, by situation."""
    cols = ["ct_alive", "t_alive", "ct_eq_start", "t_eq_start"]
    f = pd.read_parquet(FRAMES_PARQUET, columns=["round_key", "frame_idx", *cols])
    f["round_key"] = f.round_key.astype(str)
    d = df.merge(f, on=["round_key", "frame_idx"], how="left", validate="1:1")
    if d[cols].isna().any().any():
        raise ValueError("frames without features")
    p = np.clip(d[MISS_MODEL].to_numpy(float), 1e-7, 1 - 1e-7)
    d["wrong"] = (p >= 0.5) != (d.y == 1)
    d["ll"] = -np.where(d.y == 1, np.log(p), np.log(1 - p))
    w = round_weights(d.round_key.values)
    d["w"] = w / w.sum()
    gap = d.ct_eq_start - d.t_eq_start
    groupings = {
        "Seconds into the round": pd.cut(d.t_round, [-1, 20, 40, 60, 80, 100, np.inf], right=False,
                                         labels=["0–20", "20–40", "40–60", "60–80", "80–100", "100+"]),
        "Players alive": pd.cut((d.ct_alive - d.t_alive).abs(), [-1, 0, 1, 5],
                                labels=["Level", "1-player lead", "2+ player lead"]),
        "Starting equipment": pd.Categorical(
            np.where(gap.abs() < EVEN_EQ, "Roughly even", np.where((gap > 0) == (d.y == 1), "Richer team won",
                                                                   "Poorer team won")),
            categories=["Richer team won", "Roughly even", "Poorer team won"]),
    }
    rows = []
    for name, key in groupings.items():
        for g, x in d.groupby(key, observed=True):
            rows.append({"grouping": name, "group": g, "rounds": x.round_key.nunique(),
                         "share_of_play": x.w.sum(), "error_rate": (x.w * x.wrong).sum() / x.w.sum(),
                         "share_of_wrong_calls": (x.w * x.wrong).sum() / (d.w * d.wrong).sum(),
                         "share_of_loss": (x.w * x.ll).sum() / (d.w * d.ll).sum()})
    return pd.DataFrame(rows)


def plot_misses(tab: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overall = (tab.error_rate * tab.share_of_play)[tab.grouping == tab.grouping.iloc[0]].sum()
    names = list(dict.fromkeys(tab.grouping))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), facecolor=SURFACE, sharey=True,
                             gridspec_kw={"width_ratios": [6, 3.6, 3.9]})
    for ax, name in zip(axes, names):
        _style(ax)
        ax.grid(axis="x", visible=False)
        sub = tab[tab.grouping == name]
        x = np.arange(len(sub))
        ax.bar(x, 100 * sub.error_rate, width=0.68, color=MODEL_COLORS[4])
        ax.axhline(100 * overall, color=INK2, linewidth=1, linestyle="--")
        for i, e in enumerate(sub.error_rate):
            ax.text(i, 100 * e + 1, f"{100 * e:.0f}%", ha="center", va="bottom", color=INK, fontsize=9.5,
                    fontweight="bold", bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.8})
        ax.set_xticks(x, [f"{str(g).replace(' ', chr(10), 1) if name != names[0] else g}"
                          for g in sub.group], color=INK, fontsize=8.5)
        ax.set_title(name, loc="left", color=INK, fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Wrong winner called (% of play)", color=INK2)
    axes[0].set_ylim(0, 60)
    axes[0].text(5.45, 100 * overall + 0.8, f"overall {100 * overall:.0f}%", ha="right", va="bottom", color=INK2, fontsize=8.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_M.mkdir(parents=True, exist_ok=True)
    data = {s: load_all(s) for s in ("test", "val")}
    for s, df in data.items():
        model_table(df).to_csv(OUT_M / f"model_table_{s}.csv", index=False)
    tab = paired_overview(data)
    tab.to_csv(OUT_M / "paired_overview.csv", index=False)
    plot_paired(tab, OUT_F / "paired_overview.png")
    late = late_table(data["test"])
    late.to_csv(OUT_M / "late_rounds.csv", index=False)
    plot_late(late, OUT_F / "late_rounds.png")
    span = span_table()
    span.to_csv(OUT_M / "round_span.csv", index=False)
    plot_span(span, OUT_F / "round_span.png")
    misses = miss_table(data["test"])
    misses.to_csv(OUT_M / "misses.csv", index=False)
    plot_misses(misses, OUT_F / "misses.png")
    cases, d = pick_cases(data["test"])
    cases.to_csv(OUT_M / "case_rounds.csv", index=False)
    plot_cases(cases, d, OUT_F / "case_rounds.png")
    print(pd.read_csv(OUT_M / "model_table_test.csv").round(4).to_string(index=False))
    print(tab[tab.split == "test"].round(4).to_string(index=False))
    print(misses.round(3).to_string(index=False))
    print(cases.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
