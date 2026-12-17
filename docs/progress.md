# Progress

## Current status

- **Stage:** write-up (experiments stopped 2026-12-10, user's choice). Stage C (models) complete: E1, E2, E6 complete; hybrid model (Model 4) with a grid-edge check, and E3 (LSTM, with and without positions) trained and evaluated (`findings.md` Steps 8–9). Committed and pushed (`c082ce9`).
- **Done:** schema, EDA, load / clean / split / features (incl. positions), evaluation (incl. per-bucket paired CIs), Models 0–4 incl. LSTM (3b), E3, E6 (E1 architectures and full grid), Colab GPU workflow (`scripts/colab_train.sh`), findings doc / page / EDA deck, 59 unit tests
- **Waiting on:** nothing
- **Last experiment (2026-12-16):** contact features for the hybrid; no gain for the hybrid, small gain for its no-memory twin FFNN (`findings.md` Step 10).
- **Next step:** user review of the final report and deck, then submission. E4, E5, E7 left as future work.

## Open questions

5. ~~What next, given memory adds nothing on Inferno?~~ Decided 2026-12-03: E6, player positions. Still open for later: E5, LSTM, E4. (H2 per-bucket CIs done 2026-12-03.)

Settled questions, with dates (details in `decisions.md`):

1. ~~Freeze time has no frames.~~ Decided 2026-11-28: not modeled.
2. ~~Which "start-of-round equipment value"?~~ Decided 2026-11-28: `*FreezeTimeEndEqVal`.
3. ~~Stage A demos outside train.~~ Decided 2026-11-28: pinned to train.
4. ~~LightGBM's best config sits at the grid edge.~~ Decided 2026-12-01: keep the agreed 18-config grid (see `decisions.md`).

## Log

### 2026-12-16: Part 2 deck extended to 14 slides

- Added three slides: the problem (2), each model through the round (9, new `round_span.png` / `round_span.csv` from the saved CV predictions), and future work with feasibility (13). No new training.
- LSTM slide reworded: the GRU's overall test edge does not hold up on validation or in CV (it no longer contradicts the late-round slide). Phase 2 recap notes now name all three open questions.

### 2026-12-16: experiments closed; report and deck checked

- Experiments are finished (user's decision). Cross-round GRU added to the report (§10) and to the deck's conclusion and notes.
- Report and deck numbers checked against the results files. Fixed: five rounding errors in the model table, median round length (198 frames), case-study wording (LightGBM reacts late in the save round), the overfitting explanation, "Inferno is CT-sided", and the test count.

### 2026-12-16: cross-round GRU (branch `cross-round-gru`)

- `MatchSequences`, `SequenceModel.step`, chunked training with a carried state (`rnn.sequence: match`), `configs/gru_match.yaml`, `cv compare --runs`; 5 new tests, 71 pass. The shared training code still reproduces `mlp_position_grid` seed 0 exactly.
- CV -0.0007 [-0.0018, +0.0005] vs. the per-round GRU + pos; test +0.0010 [-0.0004, +0.0024]. **Rule not met, no difference.** `findings.md` Step 12.
- `main` holds everything before this (`2ae3261`, tag `before-cross-round-gru`, pushed). Not in the report or deck.

### 2026-12-16: 5-fold cross-validation of the six key models

- `src/cv.py`, `configs/cv.yaml`, `tests/test_cv.py` (3 tests, 66 pass); `setup_device` split out of `run_rnn`. 232 train + val matches, same folds for all, frozen settings, 3 seeds. Results in `results/metrics/cv/`.
- GRU + pos - MLP + pos: **+0.0014 [+0.0005, +0.0023]** in CV, so the test-only memory edge (-0.0019) does not hold. Neural models beat LightGBM by 0.006-0.008 and positions help by about 0.005, in 5 of 5 folds each. `findings.md` Step 11.
- The first Colab attempt failed when the Mac slept (lid closed) mid-upload; `push` now retries 6 times with a 20 s pause. The GRUs took ~15 min side by side on the T4. VM stopped.
- Late rounds (exploratory, Step 11b): GRU + pos beats MLP + pos after 120 s on CV and test (`late_rounds.csv`, `late_rounds.png` in the report folders).
- Both added to `report/REPORT.md` (§7, §9 Figure 3, §10, §11; final recommendation MLP + pos) and to the deck (new slides 7 and 8; 11 slides).

### 2026-12-16: error analysis in the report

- `miss_table` / `plot_misses` in `src/report_figures.py` (`results/metrics/report/misses.csv`, `results/figures/report/misses.png`). GRU + pos calls the wrong winner for 22% of test play: 75% of wrong calls come with equal players alive, 59% in the first 40 s; rounds won by the poorer team are 15% of rounds and 28% of the loss.
- `report/REPORT.md`: added to §9 as Figure 3 (case studies are now Figure 4); error-driven features added to §11 as first priority.

### 2026-12-16: contact features for the hybrid (last experiment)

- 9 contact features added (`CONTACT_FEATURES` in `src/features.py`, group `contact`); parquet rebuilt, all earlier columns bit-identical (old copy: `frames_inferno_e6.parquet`). 4 new tests, 63 pass.
- `hybrid_contact` and `hybrid_twin_contact` trained side by side on a Colab T4 (23 and 18 min). A background status call hung for 32 min after training had finished, so the VM stayed up longer than needed; results pulled by hand, session stopped.
- Test: hybrid + contact 0.4171 vs hybrid 0.4168, +0.0003 [-0.0014, +0.0020]: **the rule fixed in advance is not met**. Twin FFNN + contact 0.4162 vs twin FFNN 0.4184, -0.0022 [-0.0037, -0.0006], and -0.0019 on validation. `findings.md` Step 10.
- `report/REPORT.md` does not include this experiment yet.

### 2026-12-10: report draft

- `src/report_figures.py` (from saved predictions, ~7 s): model table with accuracy and F1 (CT positive, and macro) for every model, test and val; paired overview of 12 key comparisons (`results/figures/report/paired_overview.png`); four test rounds picked by fixed rules (typical, upset, retake, save; `case_rounds.png`, `case_rounds.csv`).
- Class balance: CT won 51.7 / 49.1 / 49.4% of rounds (train / val / test), 47.6 / 44.6 / 44.7% of frames. Accuracy and F1 agree with log loss but cannot separate the models (77.6–78.5%, macro F1 0.776–0.784).
- `report/REPORT.md` drafted in the Module 1 structure (~4,400 words, 3 figures): headline H1 met but explained by model family; positions help; no form of memory replicates.

### 2026-12-09/10: grid-edge check and E3 (LSTM) on a Colab T4

- New T4 VM (other region): 8 MB uploads timed out, so `push` now uses 2 MB parts (~12 min for 115 MB). `start` now takes chains (`a.yaml+b.yaml`); ran hybrid_small → lstm and hybrid_twin_small → lstm_position_grid side by side, 44 min in all, ~1.3 compute units (balance 262.42). Session stopped. Status check no longer matches its own command line.
- Grid-edge check (hidden 16 / 32): both picked 32 × 2 × 0.2; validation level with the main runs (0.4100 / 0.4103); on test the small hybrid is 0.0018 worse than the main one. The grid is flat; main runs stand. `findings.md` Step 8b.
- E3: LSTM 0.4231 test (= GRU 0.4231 = MLP 0.4230); LSTM + pos 0.4184 (≈ MLP + pos 0.4186; GRU + pos 0.4167, GRU − LSTM −0.0017 [−0.0033, −0.0001] on test, −0.0006 on val). The GRU + pos test edge does not carry over to the LSTM. `findings.md` Step 9.

### 2026-12-09: hybrid model (Model 4) on a Colab T4

- `HybridModel` (`src/models/recurrent.py`): GRU over the 20 position features + feed-forward over the whole current frame; twin FFNN = same with the GRU swapped for feed-forward. `build_model` and an `rnn.device` option in `src/train.py`; `configs/hybrid.yaml`, `configs/hybrid_twin.yaml`; 10 new tests, 59 pass. Smoke run end to end, then deleted. The refactor reproduced the E6 GRU 128 × 1 × 0.4 seed 0 exactly on CPU (0.41277 @ epoch 22/32).
- Colab: `scripts/colab_train.sh` (new / push / start / status / pull / stop, `colab exec` only, no ssh key). Uploads go in 8 MB parts (a single 115 MB upload times out; `colab upload` exits 0 on failure). T4 ~1.3 s per epoch vs ~5.3 s on the Mac (GRU 128 × 1); VM CPU 43 s. GPU and CPU agree to 1e-4 but are not bit-identical.
- Both grids + 5 seeds ran side by side on the T4: hybrid 17 min, twin FFNN 12 min, ~0.9 compute units. Session stopped. Runs record `9061f4c+dirty` (code not committed yet).
- Test: hybrid 0.4168, twin FFNN 0.4184, GRU + pos 0.4167. Hybrid − twin FFNN −0.0015 [−0.0031, +0.0000] (val +0.0001); hybrid − GRU + pos +0.0001. At 140 s+ the hybrid is worse than GRU + pos (−0.036 for GRU + pos − hybrid). No gain from the hybrid. `findings.md` Step 8.

### 2026-12-03: E6 full grid evaluated (Step 7)

- `mlp_position_grid` (9 min) and `gru_position_grid` (70 min) both finished cleanly, 18 configs each. Grid winners: MLP 64 × 1 × 0.4, GRU 128 × 1 × 0.4 (E1 architectures were 128 × 1 × 0.4 and 256 × 1 × 0.2). All 18 configs lie within 0.003 on validation.
- Retuned vs E1 architecture on test: MLP −0.0002, GRU −0.0003, both CIs include 0. Reusing the E1 architectures cost nothing.
- GRU + pos − MLP + pos: test −0.0019 [−0.0034, −0.0003], val −0.0006 [−0.0032, +0.0021], the same as Step 5. Per bucket, the same picture as Step 6: the late gap is an MLP weakness. New: at 120 s the GRU beats LightGBM + pos on both test and val (a single unadjusted group, so a lead only).
- Comparisons written to `results/metrics/compare_*grid*`. `findings.md` Step 7.

### 2026-12-03: sanity checks; E6 full grid launched

- Overfitting check (train / val / test, 5-copy averages, every copy reproduced its saved val predictions exactly): neural models don't overfit (test below train); LightGBM + positions does (+0.039) but still holds up on test; validation is optimistic by 0.007–0.011 for every trained model (selection), 0 for the constant. `results/metrics/overfitting_check.csv`.
- Accuracy check: 77.6–78.3% for every trained model, no significant paired difference; 64% in the first 10 s rising to ~97% after 140 s (`results/figures/accuracy_by_time_test.png`, `results/metrics/accuracy_by_time_test.csv`). `findings.md` Step 6b.
- The 4 pm reminder was lost when the session restarted. Launched the E6 full grid in the evening instead: `configs/mlp_position_grid.yaml`, `configs/gru_position_grid.yaml` (same 18-config grid as E1, new run names so the E1-architecture runs stay).

### 2026-12-03: findings page and EDA / features deck

- Findings page (HTML, figures read from the results files): `docs/findings_page.html`, published privately at https://claude.ai/artifact/BdBJqziYwJ6Wx939r2UDMU
- Deck, 15 slides (task, data, frame contents, EDA, data traps, feature groups, hand-made history, positions, what they bought, leakage guards): https://claude.ai/artifact/U9BmrJkLHuEmtao1Hpiyi3 . Uses EDA figures 04, 05, 07.

### 2026-12-03: per-bucket paired CIs (H2)

- Added `paired_by_group` and `paired_time_plot` to `src/evaluate.py`; `--compare` now also writes `paired_by_time_<split>.csv`, `paired_by_phase_<split>.csv` and a plot. Test added; 49 pass.
- E6 GRU + pos − MLP + pos on test: below 0 at 100 s, 120 s, 140 s+ and post-plant; on validation nothing. E1 GRU − MLP: only 140 s+ on test.
- Cross-check against LightGBM + pos: after 100 s the GRU is level with LightGBM, while the MLP is significantly worse (+0.007 at 100 s, +0.042 at 140 s+). The late "memory gap" is an MLP weakness on rare long rounds, not a memory gain. `findings.md` Step 6.

### 2026-12-03: E6 neural models (MLP + positions, GRU + positions)

- E1 architectures reused (user's choice), 5 seeds each, run side by side: MLP ~2 min, GRU ~17 min. Validation seed means: MLP 0.4105, GRU 0.4103. Some seeds of both stopped improving after 3–4 epochs.
- Test, round-weighted log loss: MLP + pos **0.4188** [0.4038, 0.4323], GRU + pos **0.4170** [0.4017, 0.4306]. Gains from positions: MLP −0.0042 [−0.0083, −0.0001], GRU −0.0060 [−0.0100, −0.0023].
- **GRU + pos − MLP + pos: −0.0018 [−0.0032, −0.0005]** on test, the first time memory shows a sign of helping. It grows through the round (−0.008 at 100 s, −0.010 at 120 s, −0.033 at 140 s+) and shows after the plant (0.172 vs 0.176), the shape H2 predicted.
- **It does not replicate on validation:** −0.0002 [−0.0021, +0.0017]; there the GRU is slightly worse after the plant. Per-frame test CI includes 0; seeds overlap. Treated as a hypothesis, not a finding (`findings.md` Step 5).

### 2026-12-03: findings doc; E6 position features; LightGBM + positions

- Wrote `docs/findings.md`: E1 told step by step (expectation, result, consequence), committed before any position work so the order is visible in git.
- Checked raw data: every player has `x, y, z`, velocity, view angles and `spotters` (enemies only); bomb, smokes and fires have positions; no place names or site polygons. Site centres from training plants; near radius 1,000 (see `decisions.md`).
- Added 20 position features to `src/features.py` (+ `site_centres`), group `position` in `src/train.py`. 4 new tests (values, missing bomb, nobody alive, no sites) and positions added to the causality test; 48 pass. Rebuilt the parquet (~2 min): 0 non-finite values, all E1 columns bit-identical.
- On training frames, single position features reach AUC 0.55–0.69 mid-round (T spread strongest, 0.81 after 90 s); at 20–40 s, T distance to B (0.61) is on par with T alive (0.60).
- **LightGBM + positions** (same 18-config grid; best lr 0.03, 15 leaves, min child 5,000; val seed mean 0.4157 vs 0.4216 without): test round-weighted log loss **0.4262** [0.4121, 0.4396]. **− LightGBM snapshot: −0.0037 [−0.0073, −0.0001]**. Position features take 8% of gain (T spread most). Gain is from 40 s on (80–100 s: 0.272 vs 0.286; 140 s+: 0.071 vs 0.090); 0–20 s slightly worse (0.595 vs 0.590).

### 2026-12-03: Model 2 (LightGBM + history features); LightGBM segfault fixed

- First Model 2 run segfaulted (exit 139) before the first tree; so did Model 1's config. Cause: the 12-01 fix for the torch crash made `baselines.py` import torch first, and LightGBM then crashes when it trains (two `libomp` runtimes; whichever loads second crashes). Removed the import, made `set_seeds` not import torch, added `tests/test_runtime_isolation.py` (subprocess). 44 tests pass. Model 1 re-run after the fix reproduced its committed validation scores bit for bit, then the re-run was deleted. Details in `decisions.md`.
- Model 2 = Model 1 + 12 history features, same 18-config grid (~2 min). Best: lr 0.1, 15 leaves, min child 100 (val 0.4212; grid edge again). 5 seeds: val 0.4212–0.4248; seed mean 0.4217 (Model 1: 0.4216).
- Test (seed mean): round-weighted log loss **0.4290** [0.4156, 0.4416], per frame 0.4442, Brier 0.143, AUC 0.877, ECE 0.023; across seeds 0.4306 ± 0.0016.
- **History − snapshot (LightGBM): −0.0009 [−0.0031, +0.0011]**: no measurable gain. The 12 history features take 0.3% of total gain. They are not broken: all vary, ranges are plausible, univariate AUC 0.51–0.61 (grenades thrown highest). They are redundant given the current frame.
- **GRU − LightGBM + history: −0.0059 [−0.0110, −0.0009].** Same picture as before: the neural models beat LightGBM by ~0.007 with or without history, and GRU ≈ MLP.
- **E1 summary (test, round-weighted log loss):** constant 0.6937, LightGBM 0.4299, LightGBM + history 0.4290, MLP 0.4230, GRU 0.4231. H1 met as pre-registered but explained by model family; H3: hand-made history captures nothing either; so neither learned nor hand-made memory helps on Inferno once the current frame and round context are known.
- By time and phase, Model 2 tracks Model 1 within ±0.004 everywhere (post-plant 0.181 vs 0.180).

### 2026-12-03: GRU results and headline comparison

- Grid finished (18 configs; 4 run after the resume, 2,846 s for those plus 5 seeds). Best: hidden 256, 1 layer, dropout 0.2 (val 0.4165); the three 256 × 1 configs were the top three, 2-layer configs were all worse. Final seed 0 reproduced the tuning score exactly. 5 seeds: val 0.4165–0.4189, best epochs 9–23. Seed-mean val 0.4146.
- Test (seed mean): round-weighted log loss **0.4231** [0.4078, 0.4374], per frame 0.4400, Brier 0.142, AUC 0.877, ECE 0.015; across seeds 0.4264 ± 0.0030. One random frame per round: 0.4261.
- **Headline: GRU − LightGBM = −0.0068 [−0.0119, −0.0017]** (paired, 57 test matches). The CI lies entirely below 0, so H1 is met as pre-registered.
- **But GRU − MLP snapshot = +0.0001 [−0.0015, +0.0019].** The GRU's gain over LightGBM is the same size as the MLP's (−0.0070), so it comes from the neural model family, not from memory. With round context as per-frame input, remembering the round adds nothing measurable on Inferno.
- By time, GRU ≈ MLP in every 20 s bucket up to 140 s (within ±0.003). The one visible gap is 140 s+ (GRU 0.072, MLP 0.107, LightGBM 0.090), late post-plant frames from few rounds; not tested with a CI. By phase: live 0.491 vs 0.492, planted 0.175 vs 0.175.
- Outputs: `results/metrics/gru/`, `compare_lgbm_snapshot_vs_gru_vs_mlp_snapshot_vs_constant/`, `compare_mlp_snapshot_vs_gru/`, figures under `results/figures/`.

### 2026-12-02: GRU run resumed

- The first GRU run had stopped after 14 of 18 grid configs (last write 2026-12-01 11:06; no process left, no seed runs). Probably the Mac slept: one config took 1,500 s against ~200 s for its neighbours.
- Added `--resume` to `src/train.py` (rnn only): keeps the run directory, skips configs already in `tuning.csv`, and now also saves `history.csv` after each config. `tests/test_train.py` (3 tests); 43 pass. Relaunched under `caffeinate -i` for the 4 missing configs (256 hidden) plus best × 5 seeds.
- Partial grid, validation only: best so far 256 × 1 × 0.2 at 0.4165, vs. MLP snapshot 0.4169 and LightGBM 0.4207. GRU and MLP are within the epoch-to-epoch noise (±0.005).
- Ticked the MLP snapshot in the checklist (it was done on 2026-12-01 but not ticked).

### 2026-12-01: neural-model pipeline (dataset, GRU / LSTM / MLP)

- Wrote `src/dataset.py` (train-only scaler, one sequence per round of scored frames, end padding, masks), `src/models/recurrent.py` (`SequenceModel` with a GRU, LSTM or MLP core; masked BCE), the rnn branch of `src/train.py`, `configs/gru.yaml`, `configs/mlp_snapshot.yaml`, `tests/test_dataset.py`. 40 tests pass.
- Checks on real data: 5,435 / 707 / 1,505 rounds; frames per split equal the parquet's scored frames; sequence length median ~197, max 312; validation features under the training scaler have means within ±0.08 and std 0.98–1.14; the scaler's CT-equipment mean equals the EDA's training mean. Random batches are ~35% padding.
- CPU beat MPS (~10 s vs ~18 s per epoch, hidden 128 × 2 layers), so training runs on CPU, 4 threads per run.
- Found and fixed a segfault: torch crashes if LightGBM's `libomp` loads first. LightGBM is now imported lazily in `src/train.py`, and `baselines.py` imports torch first.
- Smoke test (hidden 16, 2 epochs) ran end to end and was deleted: val round-weighted log loss 0.4305 already (LightGBM 0.4207); reproducible across the tuning and final seed-0 runs.
- Launched the GRU and MLP-snapshot grids.

### 2026-12-01: MLP snapshot

- Grid of 18 in 15 min (CPU, alongside the GRU). Best: hidden 128, 1 layer, dropout 0.4 (val 0.4169); configs span 0.4169–0.4216, and 2-layer × 256 is worst. 5 seeds: val 0.4169–0.4191, best epochs 14–30.
- Test (seed mean): round-weighted log loss **0.4230** [0.4071, 0.4379], per frame 0.4406, Brier 0.142, AUC 0.878, ECE 0.010; across seeds 0.4251 ± 0.0011. One random frame per round: 0.4256.
- **MLP − LightGBM snapshot: −0.0070 [−0.0122, −0.0019]** (paired, 57 test matches). The neural snapshot is slightly better than LightGBM, mostly at 40–140 s; equal in the first 20 s; worse at 140 s+. So the GRU-vs-LightGBM headline will mix model family with memory; GRU vs. MLP isolates memory (decision 8).
- Validation loss wobbles ~±0.005 between epochs (constant lr 1e-3), with the same pattern across configs that share a seed (same batch order). Early stopping therefore partly picks a lucky epoch; config gaps are within this noise. Selection uses validation only, so test is unaffected, and the same protocol applies to the GRU.

### 2026-12-01: Model 0, Model 1 (LightGBM), evaluation

- Wrote `src/evaluate.py` (metrics with per-frame and round weighting, time / phase breakdowns, paired match bootstrap, random-frame score, reliability and time plots, frame-set check), `src/models/baselines.py`, `src/train.py`, `src/utils.py`, `configs/constant.yaml`, `configs/lgbm_snapshot.yaml`, `tests/test_evaluate.py`. 27 tests pass.
- **Constant:** p = 0.476 (per-frame training rate; per-round rate 0.517). Test round-weighted log loss **0.6937** [0.6906, 0.6969].
- **LightGBM snapshot:** grid of 18 on validation (~2 min total). Best: lr 0.1, 15 leaves, min child 1,000 (val 0.4207). 5 seeds: val 0.4207–0.4252, 60–156 trees. Test (seed mean): round-weighted log loss **0.4299** [0.4160, 0.4429], per frame 0.4448, Brier 0.144, AUC 0.876, ECE 0.021; across seeds 0.4315 ± 0.0016. One random frame per round: 0.4326.
- LightGBM − constant: −0.264 [−0.278, −0.251] (paired, 57 test matches).
- By time (round-weighted log loss, LightGBM): 0.59 at 0–20 s, 0.45 at 40–60 s, 0.29 at 80–100 s, 0.09 at 140 s+. Live 0.497, post-plant 0.180. Well calibrated (ECE 0.02).
- Top features by gain: CT equipment (20%), T armor, T equipment, T alive, CT armor.
- Tuning is noisy: best config at the grid edge, config gaps ≈ seed gaps. Decided to keep the 18-config grid.

### 2026-12-01: setup leftovers and EDA on the training split

- Wrote `.gitignore` for a lean repo: data, model checkpoints, caches, environments and editor files are out; code, docs, tests, the notebook and `results/` figures and metrics are in (26 files, ~0.9 MB at this point). Repo initialized, first commit made and pushed to the GitHub remote.
- Virtual environment: Python 3.13.11 at `~/.venvs/cs-round-forecast`, symlinked as `.venv` (`venv` refuses paths containing `:`). Installed torch 2.15, lightgbm 4.7, pandas 3.1, numpy 2.5. All 18 tests pass. Added `ipykernel` and `nbconvert` to `requirements.txt`.
- Re-ran `01_explore.ipynb` on the 205 training matches (5,435 rounds, 1.05M scored frames; ~45 s, 1.5 GB peak). Figures in `results/figures/eda/` replaced. Main changes from Stage A:
  - CT win rate **51.7%** (Stage A 61%); constant baseline ≈ 0.52. Pistol rounds lean T (CT 48% / 42%).
  - Plant rate 56%; CT wins 23% planted vs 89% unplanted.
  - Freeze-end equipment still beats round-start equipment (round-level AUC 0.71 vs 0.64).
  - Early-round snapshot signal is mostly economy (equipment AUC 0.72 in the first 20 s vs 0.53–0.55 for alive / HP).
  - The crude history preview flipped direction and is confounded by HP, so no clear history effect from it.
- New data caveat: 5 frames with `players: null` (T side, end of a map's last round, all T dead); null → empty list is correct and already handled. Recorded in `docs/schema.md`.
- No change to features or cleaning needed.

### 2026-11-28: cleaning on train, features

- Cleaning on the 205 training matches: 0 of 5,435 rounds dropped. Flags reviewed: two Online demos with slightly late first frames and gaps up to 1.04 s (harmless), and 4 mid-round disconnects of live players (kept). `short_roster` replaced by the more precise `alive_player_left`.
- Wrote `src/features.py`: 22 frame features, 7 context features, 12 history features. Built for all 289 demos in ~50 s: 1.55m frames (1.47m scored), 0 non-finite values, every frame has a split. Train 1.05m / val 135k / test 287k scored frames.
- Sanity checks on train: team HP never rises within a round (no healing). Frames with 0 CT alive are all T wins (kept). Two rounds had parser start-equipment 0, now using a first-frame fallback.
- `tests/test_features.py`: label broadcasting, round-end exclusion, late plants, feature values, history values, and a causality test (changing the future leaves past features unchanged). 18 tests pass.

### 2026-11-28: match-level split

- Wrote `src/split.py`. Built the round table for all 289 demos (`data/processed/round_table_all.csv`, ~47 s): 7,647 rounds, none dropped. Full-Inferno CT win rate is **51.0%**, not the 61% seen in Stage A.
- Split stratified by subset × match CT-rate tercile, seed 0: train 204 / val 27 / test 58 matches. CT win rate 0.510 / 0.517 / 0.505, plant rate 0.561 / 0.563 / 0.574, LAN/Online 87/117, 12/15, 25/33. All splits cover Jan 2021 – May 2022.
- `tests/test_split.py` (no match in two splits, deterministic, strata present in every split, saved split keeps every match's rounds together) and `tests/test_clean.py` (phases, late plants, labels): 10 passed. Installed `pytest`.
- 3 of the 5 Stage A (EDA) demos landed in val/test, so all 5 were pinned to train and the other 284 re-stratified. **Final split: 205 / 27 / 57 matches**, CT win rate 0.517 / 0.491 / 0.494, plant rate 0.560 / 0.583 / 0.571. 11 tests pass (added a pinning test).

### 2026-11-28: load and clean (Stage A)

- Wrote `requirements.txt`, `src/load.py` (one demo at a time, metadata incl. `matchId`/`subset`, Stage A sample reproduced from the manifest) and `src/clean.py` (drop rules, flags, round table, `frame_phase`, `is_planted`, `round_label`).
- `python -m src.clean` on the 5 Stage A demos: 154 rounds, **0 dropped, 0 flagged**. Counts match the EDA exactly (CT 61%, planted 49%, scored frames median 192 / range 40–306, 23,491 live + 4,963 planted + 1,487 round-end frames, 11 overtime rounds). Round table in `data/processed/round_table_stage_a.csv`.
- Two first-pass flags turned out to be harmless and were narrowed: the first frame is 0–63 ticks after freeze end (fixed 0.5 s grid), and short rosters happen only after all T players died in a map's last round with the bomb still planted. `docs/schema.md` updated.
- Cleaning rules are provisional (nothing to drop in Stage A); logged in `decisions.md`.

### 2026-11-28: framing and plan review

- Project framed as snapshot (LightGBM) vs. RNNs (GRU, optional LSTM); written into `CLAUDE.md`. LightGBM chosen over XGBoost.
- Freeze time is not modeled (no frames in ESTA). README and CLAUDE.md updated, plus two README fixes (history features → Model 2; bomb-carrier-in-zone feature).
- Reviewed the plan for decisions still open before model building. All 11 recommendations approved and logged in `decisions.md` (headline metric, H1 success criterion, split stratification, fairness rules, tuning budget, time buckets).
- Full Inferno download approved and done: 289 demos (124 LAN, 165 Online), 765 MB on disk, all byte sizes verified.
- `matchId` check on all 289: 289 distinct matches, one Inferno demo each, no duplicates, none spanning LAN and Online. Five team-pair rematches at the same event are separate matches (different dates, IDs, HLTV URLs). Details in `docs/schema.md`.

### 2026-11-19: EDA on Stage A (5 demos)

- Built `notebooks/01_explore.ipynb` (runs top to bottom in ~7 s). It saves 7 figures to `results/figures/eda/`. Full findings are in the notebook's last cell; the main ones:
  - CT won 61% of rounds (Inferno is CT-sided), so the constant baseline will be about 0.6.
  - 49% of rounds had a plant. CT won 24% of planted rounds and 96% of unplanted ones.
  - Scored frames per round: median 192, max 306. Sampling is regular (longest gap 0.71 s).
  - The AUC of single snapshot features rises from 0.54–0.65 in the first 20 s to ~0.98 after 100 s. Any gain from history must come early and mid round.
  - New data issues:
    - `isInBombZone` is only set for the bomb carrier, so that feature is replaced by "bomb carrier in a bomb zone".
    - 2 rounds have a plant after `endTick`, so planted means `bombPlantTick < endTick`.
    - CT full buys cost ~$5k more than T full buys, so equipment is given per side.
  - The history preview (even man count, split by who died last) shows a 50% vs 43% gap that is within noise at 154 rounds.
- Updated `docs/schema.md` and `docs/decisions.md` with the above.

### 2026-11-19: download and schema (Stage A)

- Read `README.md` and `CLAUDE.md`. Found that ESTA has LAN (680) and Online (878) subsets, not LAN only; fixed README §3. Agreed to use both.
- Wrote `src/download.py`.
  - `manifest` reads the first 8 KB of every file to get its map (ESTA filenames are UUIDs).
  - `fetch` downloads one map with nested seeded sampling.
  - Manifest: 289 Inferno demos (124 LAN, 165 Online), 801 MB compressed.
- Downloaded 5 Inferno demos (15 MB, seed 0): 154 rounds, 29,941 frames.
- Schema check (details in `docs/schema.md`):
  - LAN and Online have identical keys.
  - `matchId` (series ID) exists but sits at the end of each file.
  - No frames during freeze time; the round-end phase is about 10 frames (none in a map's last round).
  - `frame.seconds` is the time since the phase began (it resets at the plant).
  - `teamEqVal` includes dead players' equipment, so team equipment must be summed over alive players.
  - Player order is shuffled between frames.
  - `ping` reveals LAN vs. Online, so it is excluded.
  - Scores, side swaps and round numbers are consistent in all 154 rounds.
  - Sample CT win rate is 61%; 49% of rounds had a plant.
