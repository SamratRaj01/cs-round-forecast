# CS Round Forecast

Class project: frame-by-frame round win probability in professional CS:GO. **The core comparison is snapshot models vs. RNNs**: a LightGBM model that sees only the current frame against a GRU that remembers the round so far. Full design is in `README.md`. Read it before starting any new piece of work.

## Core comparison

- **Question:** does memory of the round make predictions better?
- **Snapshot side:** LightGBM (chosen over XGBoost on 2026-11-28), plus an MLP snapshot as a same-family neural control.
- **RNN side:** GRU is the main model; LSTM is the optional check.
- **Headline result:** GRU vs. LightGBM snapshot on identical test frames, **round-weighted log loss**, with a paired bootstrap over test matches. Supporting comparisons: GRU vs. MLP snapshot (isolates memory from model family) and GRU vs. LightGBM + history features (learned vs. hand-made memory).
- **Success criterion (fixed before training):** memory helps (H1) if the 95% paired-bootstrap CI of (GRU − LightGBM) round-weighted log loss lies entirely below 0. Each model's predictions are averaged over its 5 seeds first.
- **Fairness rules:** all models train per-frame and unweighted; one fixed split for every model and seed; round context goes in as per-frame features for every model in E1; comparable tuning budgets (GRU: 18-config grid × 1 seed, then best × 5 seeds; LightGBM: similar). The MLP snapshot is the GRU with the recurrent layer swapped for feed-forward layers.
- **Split:** stratified by subset (LAN / Online). Overtime rounds are kept. Round-context equipment is `*FreezeTimeEndEqVal`.

## One-paragraph summary

Each round of a CS:GO map is one sequence of game frames sampled at 2 Hz (ESTA dataset). After every frame the model outputs P(CT wins this round | frames so far). Every frame is labeled with its round's final result (1 = CT won, 0 = T won). The research question is how much remembering the round's history improves on a model that sees only the current frame. Start with the Inferno map only.

## Non-negotiable design decisions

These came out of the planning phase. Do not change them without asking me first.

1. **Split by match, never by round.** Train / val / test = 70 / 10 / 20 by match ID. Rounds from the same match must stay together.
2. **One round = one sequence.** The GRU hidden state starts fresh at the start of every round. Never carry hidden state across rounds.
3. **Round-level context is explicit input**, not hidden-state carryover: round number, score (CT, T), half, start-of-round equipment value (CT, T).
4. **Labels:** every frame in a round gets the round's result. No per-frame labels exist.
5. **Exclude the round-end phase** from both the loss and all metrics.
6. **Causal only:** the prediction at frame t may use frames 1..t only. No bidirectional models, no future features, no normalization that uses test data.
7. **Fit scalers on the training set only.**
8. **All models are scored on exactly the same test frames.**
9. **Report round-weighted metrics** (average within each round, then across rounds) alongside per-frame averages.

## Models to build

| # | Model | Input |
|---|---|---|
| 0 | Constant | training CT win rate |
| 1 | Snapshot (LightGBM, MLP) | current frame + round context |
| 2 | Snapshot + history features | Model 1 + hand-made history features (see README §5) |
| 3 | GRU | all frames so far + round context |
| 3b | LSTM (optional) | same as GRU |

## Evaluation

Primary metric: log loss. Also Brier score, ECE (10 bins), reliability diagram, accuracy, AUC. Break down by seconds into the round (20 s buckets) and by phase (live / post-plant; ESTA has no freeze-time frames, so freeze time is not modeled). 5 seeds per model; 95% bootstrap CIs resampling test matches.

## Data

- Source: ESTA, https://github.com/pnxenopoulos/esta (CC BY-SA 4.0). One compressed JSON per map demo.
- Raw files go in `data/raw/`. Processed tensors and split files go in `data/processed/`. Neither is committed.
- **The exact JSON schema is not confirmed yet.** Field names in the README are descriptive. Inspect real files before writing feature code, and record the confirmed field names in `docs/schema.md`.
- ESTA was produced by an older CS:GO-era release of `awpy`. Current `awpy` targets newer demo formats, so read the JSON files directly with the standard library instead of depending on `awpy`.

## Stack

Python 3.11+, numpy, pandas, scikit-learn, lightgbm, torch, matplotlib, pyyaml. Use `pack_padded_sequence` or explicit masks for padded batches.

## Repository layout

```
configs/          experiment configs (yaml)
data/raw/         ESTA files (gitignored)
data/processed/   cached features and splits (gitignored)
docs/             schema notes, decisions log
src/              load, clean, features, split, dataset, models/, train, evaluate
notebooks/        exploration and analysis
results/          metrics/ and figures/
tests/            unit tests
```

## Working conventions

- Work in small steps and show me the result of each before moving on, especially anything that touches data loading, splits or labels.
- Keep a short decisions log in `docs/decisions.md` for any choice not already in this file or the README.
- At the end of each step, update `docs/progress.md` (status, open questions, dated log) and tick `docs/checklist.md`.
- Confirmed ESTA field names and data caveats are in `docs/schema.md`. Check it before writing loading or feature code.
- Set random seeds everywhere (numpy, torch, lightgbm) and record them in results.
- Every experiment run writes its config and metrics to `results/metrics/<run_name>/`.
- Write unit tests for: the match-level split (no match appears in two splits), label broadcasting, round-end exclusion, and padding masks.
- Don't download the whole dataset without checking with me. Start with a handful of Inferno files.

## Commands

Fill these in as the project takes shape.

```
# install (venv lives outside the project: the ':' in 'Applied AI:ML' breaks venv; .venv is a symlink)
python3.13 -m venv ~/.venvs/cs-round-forecast && ln -s ~/.venvs/cs-round-forecast .venv
.venv/bin/pip install -r requirements.txt

# EDA notebook (training split, ~45 s)
cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_explore.ipynb

# data: index all ESTA files by map (header scan, ~1 min), then download one map
python -m src.download manifest
python -m src.download fetch --map inferno --subset all --n 30 --seed 0   # omit --n for all

# clean: round table + drop log (Stage A's 5 demos by default; --all for every demo)
python -m src.clean
python -m src.clean --all

# split: fixed 70/10/20 by match, stratified (writes data/processed/split.csv; refuses to overwrite without --force)
python -m src.split

# tests
pytest

# build features (all demos, ~2 min; site centres from training plants first) -> data/processed/frames_inferno.parquet, sites_inferno.json
python -m src.features --map inferno

# train (writes results/metrics/<run_name>/; refuses to overwrite without --force)
python -m src.train --config configs/constant.yaml        # Model 0, ~2 s
python -m src.train --config configs/lgbm_snapshot.yaml   # Model 1, 18-config grid + 5 seeds, ~2 min
python -m src.train --config configs/gru.yaml             # Model 3, 18-config grid + 5 seeds, CPU, hours
python -m src.train --config configs/gru.yaml --resume    # rnn: continue an interrupted grid (skips configs in tuning.csv)
# long runs: prefix with `caffeinate -i` so the Mac does not sleep mid-run
python -m src.train --config configs/mlp_snapshot.yaml    # MLP snapshot, same grid
python -m src.train --config configs/lgbm_history.yaml   # Model 2, same grid as Model 1, ~2 min
python -m src.train --config configs/lgbm_position.yaml  # E6: + position features, ~3 min
python -m src.train --config configs/gru_position_grid.yaml  # E6 full grid (also mlp_position_grid), CPU, ~4-5 h
python -m src.train --config configs/hybrid.yaml         # Model 4 hybrid (also hybrid_twin.yaml); rnn.device: cuda
# Colab GPU (google-colab-cli, signed in once with `colab sessions`); the VM bills until `stop`
scripts/colab_train.sh new hybrid T4 && scripts/colab_train.sh push hybrid
scripts/colab_train.sh start hybrid configs/hybrid.yaml configs/hybrid_twin.yaml   # detached; check with `status hybrid`
scripts/colab_train.sh pull hybrid hybrid hybrid_twin && scripts/colab_train.sh stop hybrid
# note: never load torch and lightgbm in one process (macOS libomp segfault, either order)

# 5-fold cross-validation over train + val matches (one model per process; --device cuda on a GPU)
python -m src.cv folds && python -m src.cv run --model mlp_position_grid && python -m src.cv compare

# evaluate (test split by default; --split val)
python -m src.evaluate --run <run_name>
python -m src.evaluate --compare constant lgbm_snapshot   # paired bootstrap, time/phase tables, figures
```
