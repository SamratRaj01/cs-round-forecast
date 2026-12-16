# Checklist

Tick items as they are finished. What happened in each step is in [`progress.md`](progress.md); reasons for choices are in [`decisions.md`](decisions.md).

## 0. Setup

- [x] Project folders (`configs/ data/ docs/ src/ tests/ results/ notebooks/`)
- [x] `.gitignore` for `data/raw/` and `data/processed/`
- [x] `requirements.txt`
- [x] Virtual environment and install (`~/.venvs/cs-round-forecast`, symlinked as `.venv`; see `decisions.md` 2026-12-01)
- [x] `git init` and first commit (2026-12-01; remote `origin` on GitHub)

## 1. Stage A: 5 Inferno demos (schema and code)

- [x] Download script `src/download.py` (`manifest`, `fetch`)
- [x] Manifest of all 1,558 files: `data/raw/manifest.csv`
- [x] Download 5 Inferno demos (3 LAN, 2 Online, seed 0)
- [x] Confirm field names → `docs/schema.md`
- [x] Fix README §3: LAN + Online subsets
- [x] `notebooks/01_explore.ipynb`: EDA (labels, lengths, phases, feature ranges, snapshot signal, economy, example rounds); figures in `results/figures/eda/`
- [x] Settle the two open questions: freeze-time phase, which equipment value to use as round context
- [x] Pre-model decisions fixed (headline metric, success criterion, fairness rules; `decisions.md` 2026-11-28)
- [x] `src/load.py`: read a demo, return rounds with `matchId`, `demoId`, `subset`
- [x] `src/clean.py`: drop warmup, restarted, broken or very short rounds; log what was dropped (Stage A: 0 of 154 dropped)
- [x] Phase per frame (live / planted / round end): `clean.frame_phase`; the mask itself is built in `features.py`
- [x] Label per round (`winningSide == "CT"`), broadcast to frames
- [x] `src/features.py`: per-frame features + round context (README §5)
- [x] Unit tests: label broadcasting, round-end exclusion (`tests/test_features.py`, plus a causality test)

## 2. Full Inferno (Stage B and C)

- [x] Approval to download the other 284 Inferno demos (~790 MB)
- [x] Download, then check `matchId`: one Inferno demo per match? any duplicates? (yes, one per match; no duplicates)
- [x] `src/split.py`: 70 / 10 / 20 by `matchId`, stratified by subset × CT-rate tercile, Stage A demos pinned to train, saved to `data/processed/split.csv`
- [x] Unit test: no match appears in two splits (`tests/test_split.py`; also `tests/test_clean.py` for phases and labels)
- [x] Stage B: full pipeline on the **training split** (cleaning checked on all 205 training matches, not just ~30)
- [x] Re-run the schema checks on all 289 demos; update `docs/schema.md`
- [x] Re-run `01_explore.ipynb` on the training split
- [x] Cached features for all Inferno: `data/processed/frames_inferno.parquet` (tensors are built from it in `dataset.py`)

## 3. Models

- [x] Scalers fit on the training split only (`src/dataset.Scaler`; tested)
- [x] Seeds set everywhere (numpy, torch, lightgbm) and recorded (`src/utils.set_seeds`; seeds + environment in each run's `run_info.json`)
- [x] Model 0: constant (training CT win rate)
- [x] Model 1: LightGBM snapshot
- [x] Model 1: MLP snapshot
- [x] History features (README §5): built in `src/features.py`
- [x] Model 2: snapshot + history features
- [x] `src/dataset.py`: padding and masks
- [x] Unit test: padding masks (`tests/test_dataset.py`, plus causality, padding invariance, fresh hidden state, MLP has no memory)
- [x] Model 3: GRU (hidden state reset every round)
- [x] Model 3b: LSTM (`lstm`, `lstm_position_grid`; Colab T4)
- [x] Hyperparameter tuning on validation (GRU and LightGBM; 18 configs each, `results/metrics/*/tuning.csv`)

## 4. Evaluation

- [x] `src/evaluate.py`: log loss, Brier, ECE (10 bins), accuracy, AUC (`tests/test_evaluate.py`)
- [x] Per-frame and round-weighted averages
- [x] Round-end frames excluded; all models scored on identical test frames (`check_frame_set`)
- [ ] Breakdowns: 20 s time buckets, phase, round type (pistol / eco / full buy) (time and phase done; round type waits for buy-type cutoffs)
- [x] Reliability diagrams
- [x] 5 seeds per model, mean and std
- [x] 95% bootstrap CIs resampling test matches (single-model and paired)
- [x] One random frame per round (ESTA paper comparison)
- [x] Each run writes config + metrics to `results/metrics/<run_name>/`

## 5. Experiments

- [x] E1: Models 0, 1, 2, 3 on Inferno (`compare_lgbm_snapshot_vs_lgbm_history_vs_gru_vs_mlp_snapshot`)
- [x] E2: log loss by time into round and by phase (tables, plots, per-bucket paired CIs: `paired_by_*`)
- [x] E3: GRU vs. LSTM (no difference without positions; with positions LSTM ≈ MLP; `findings.md` Step 9)
- [ ] E4: round context as features vs. as `h_0`
- [ ] E5: GRU without round context
- [x] E6: player-position features (E1 architectures and full grid; retuning changed nothing; late GRU-vs-MLP gap is an MLP weakness; `findings.md` Steps 5–7)
- [x] Model 4: hybrid (GRU over positions + feed-forward) and its twin FFNN, on a Colab T4 (`findings.md` Step 8; grid-edge check at hidden 16 / 32, Step 8b)
- [x] Contact features for the hybrid and its twin FFNN (no gain for the hybrid; `findings.md` Step 10)
- [x] 5-fold cross-validation of the six key models (`findings.md` Step 11)
- [x] Cross-round GRU: memory carried through the match (no difference; `findings.md` Step 12)
- [ ] E7: repeat E1 on Mirage (optional)
- [ ] E8: all maps with a map embedding (stretch)

## 6. Write-up

- [x] `p_t` plots for test rounds, including an upset and a save (`results/figures/report/case_rounds.png`)
- [x] Results tables and figures in `results/` (`results/metrics/report/`, `results/figures/report/`)
- [ ] Report (draft in `report/REPORT.md`, awaiting review)
- [ ] Presentation
