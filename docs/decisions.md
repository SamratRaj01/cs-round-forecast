# Decisions log

Choices not already fixed in `CLAUDE.md` or `README.md`. Newest last.

## 2026-11-19 — Downloading ESTA

- **How files are found.** ESTA filenames are UUIDs (the `demoId`), so the map is unknown until a file is opened. `python -m src.download manifest` range-requests the first 8 KB of every file, decompresses that prefix and records `mapName`, `tickRate`, etc. in `data/raw/manifest.csv` (about 12 MB of traffic in total, not 3.9 GB).
- **Dev samples are nested.** `fetch` shuffles candidate files with a seed and takes the first `n`, so with the same seed and subset a larger sample always contains a smaller one.
- **Match ID is at the end of each file.** `matchId`, `demoId`, `competitionName`, `hltvUrl`, `matchDate`, `matchName` come after `gameRounds`, so they can only be read from a fully downloaded file. `matchId` is the series ID to split on.
- **ESTA has two subsets.** `data/lan/` (680 demos) and `data/online/` (878 demos). README §3 described all 1,558 as LAN, which was incorrect (now fixed). Inferno = 124 LAN + 165 Online = 289.
- **Use both LAN and Online** (agreed 2026-11-19). LAN only would leave ~3,400 Inferno rounds and ~25 test matches. Keep `subset` as a column for a LAN vs. Online breakdown; it is not a model input.
- **Stage the data.** Stage A uses the 5 demos already downloaded (3 LAN, 2 Online, seed 0). The other 284 Inferno demos are downloaded only after approval. Once they are, the match split is fixed first, and later dev work uses training matches only.

Manifest counts per map:

| map | lan | online | total | MB (xz) |
|---|---|---|---|---|
| inferno | 124 | 165 | 289 | 801 |
| mirage | 130 | 148 | 278 | 679 |
| nuke | 116 | 144 | 260 | 621 |
| dust2 | 75 | 122 | 197 | 520 |
| overpass | 75 | 106 | 181 | 507 |
| vertigo | 77 | 92 | 169 | 429 |
| ancient | 83 | 49 | 132 | 330 |
| train | 0 | 52 | 52 | 115 |

## 2026-11-19 — Feature sources (from the schema check, see `docs/schema.md`)

Decided (these follow directly from what the data contains):

- **Team equipment value is summed over alive players**, not taken from `teamEqVal`, because dead players keep their `equipmentValue`.
- **Players are aggregated or keyed by `steamID`**, never indexed by list position, because the order changes between frames.
- **`ping` is not a feature.** LAN ≈ 5 ms vs. Online ≈ 23 ms, so it would mostly encode the subset.
- **Time comes from ticks**: `(tick - ref_tick) / tickRate`, since tick rates are 127 or 128. `frame.seconds` already equals seconds since the phase began.
- **Round-end phase = `tick ≥ endTick`.**
- **Grenade events are timed by `throwTick`; kills are counted by `victimSide`** (`attackerSide` can be null).

Proposed, awaiting approval:

- **No freeze-time phase.** The data has no frames before `freezeTimeEndTick`, so the phase one-hot becomes live / planted and the phase breakdown becomes live / post-plant. CLAUDE.md and README currently list freeze time.
- **Start-of-round equipment value = `ctFreezeTimeEndEqVal` / `tFreezeTimeEndEqVal`** (after buying, equal to the first frame's equipment value, so it is causal), not `*RoundStartEqVal` (before buying). Our own buy-type buckets are derived from it; the parser's `*BuyType` and `*RoundSpendMoney` are not used.

## 2026-11-19 — From the EDA (`notebooks/01_explore.ipynb`)

Decided (forced by the data):

- **"Players in a bomb zone" is replaced by "bomb carrier in a bomb zone"** (`t_carrier_in_bombzone`). `isInBombZone` is only set for the bomb carrier, never for CT. Zone presence for other players waits for position features (E6).
- **Planted means `bombPlantTick < endTick`.** Two rounds record a plant after the round ended.
- **Equipment goes in per side, not only as a difference.** CT full buys cost ~$5k more than T full buys, so a raw CT − T difference mislabels ordinary full-buy rounds as "CT richer".
- **No cleaning rule on round length above ~10 frames.** Real fast rounds can be only 40 scored frames (20 s).

Evidence for the open proposals:

- Freeze-end equipment predicts the round winner better than round-start equipment (round-level AUC 0.63 vs 0.57), which supports the `*FreezeTimeEndEqVal` proposal.

## 2026-11-28 — Framing and baseline

- **The project is framed as snapshot vs. RNNs** (written into `CLAUDE.md`).
- **Snapshot baseline is LightGBM, not XGBoost.** Similar accuracy expected; LightGBM was already in the plan and stack.
- **Freeze time is not modeled** (approves the 2026-11-19 proposal). ESTA has no frames before `freezeTimeEndTick`. Phase is live / planted; the phase breakdown is live vs. post-plant; H2 now reads "smallest in the first seconds of live play". README and CLAUDE.md updated.
- **README fixes:** history features belong to Model 2 (README said Model 3); "players in a bomb zone" replaced by "bomb carrier in a bomb zone" per the EDA decision.

## 2026-11-28 — Pre-model decisions (all approved before any model is trained)

Data and split:

1. **Round-context equipment = `ctFreezeTimeEndEqVal` / `tFreezeTimeEndEqVal`** (after buying). Approves the 2026-11-19 proposal.
2. **Full Inferno download approved** (all 289 demos).
3. **Split:** match-level 70 / 10 / 20, **stratified by subset (LAN / Online)**, random (not by date). **One fixed split** for every model and seed; seeds only change model initialization / training randomness. Known limitation: the same teams appear in train and test.
4. **Overtime rounds are kept**, with half = overtime as a context feature.

Judging "memory helps" (fixed in advance):

5. **Headline metric = round-weighted log loss.** Per-frame log loss is reported alongside.
6. **H1 success criterion:** the 95% paired-bootstrap CI of (GRU − LightGBM snapshot) round-weighted log loss lies entirely below 0. Bootstrap resamples test matches; each model's predictions are first averaged over its 5 seeds.
7. **All models train per-frame, unweighted** (same as the GRU's masked BCE). Evaluation reports both weightings.

Model details:

8. **MLP snapshot = the GRU with the recurrent layer replaced by feed-forward layers**: same input projection, width, dropout, optimizer and early stopping. GRU vs. MLP then isolates memory.
9. **E1 gives round context as per-frame features** to every model. `h_0` from context is an E4 variant only.
10. **Tuning budget:** GRU grid from README §9 (18 configs) with 1 seed each, best config re-run with 5 seeds. LightGBM gets a grid of similar size on the same validation set, best config with 5 seeds.
11. **Time buckets use seconds since freeze end** (total time into the round), continuing through the plant. Phase is broken out separately.

## 2026-11-28 — Cleaning rules (`src/clean.py`)

Provisional: they drop nothing in Stage A, so they are re-checked on the training split before being final.

- **Drop:** `isWarmup`; `winningSide` not CT/T; fewer than 10 scored frames (5 s); an earlier copy of a repeated `roundNum` (restart: keep the replay).
- **Flag only, do not drop:** score inconsistencies (tracked per team name, so side swaps are handled), round-number gaps, a demo not starting at round 1, unsorted frames, first frame more than one frame interval from freeze end, scored frame gaps over 1 s, and a short roster where a live player could be missing. Flagged rounds are reviewed by hand before deciding.
- `weaponFires` and `flashes` are dropped at load time (no planned feature uses them).

## 2026-11-28 — The split (`src/split.py`, `data/processed/split.csv`)

- **Stratified by subset × tercile of the match's CT round-win rate** (terciles within each subset; 6 strata). Each stratum is shuffled with seed 0 and divided 70 / 10 / 20 with largest-remainder rounding. Asked for on 2026-11-28 so that no split is unusually CT- or T-heavy.
- **Using the win rate to assign splits is not leakage**: it decides only which matches go where, never enters a model, and every model is scored on the same test frames.
- **The split is fixed.** `python -m src.split` refuses to overwrite `split.csv` without `--force`.
- **The 5 Stage A demos are pinned to train** (decided 2026-11-28). The EDA compared features by how well they predict the winner (e.g. equipment AUC 0.63 vs 0.57) on those 5 before the split existed, and an unpinned split put 2 of them in test and 1 in val. Pinning keeps the test set unexamined. The other 284 matches are stratified as above. **All further exploration uses training matches only.**
- Result (final): 205 / 27 / 57 matches (70.9 / 9.3 / 19.7%); CT round-win rate 0.517 / 0.491 / 0.494; plant rate 0.560 / 0.583 / 0.571. The pinned 5 are CT-heavy (61%), which nudges train up. A 2–3 point gap is within match-sampling noise (sd of a split's CT rate ≈ 0.13 / √57 ≈ 0.017) and costs the constant baseline about 0.001 in log loss.

## 2026-11-28 — Cleaning confirmed on the training split

- **No round is dropped** in the 205 training matches (5,435 rounds). The shortest real rounds have 26 scored frames, so the 10-frame minimum only guards against broken rounds. Cleaning rules are final.
- `short_roster` replaced by **`alive_player_left`**: flags a player who was alive in one frame and missing from the next (mid-round disconnect; 4 training rounds). Dead players leaving the server is harmless and no longer flagged. Flagged rounds are kept: the team really plays a player down, and the features reflect that.
- `first_frame_off` / `big_gap` (2 Online demos, first frame up to 1 s late, gaps up to 1.04 s) are harmless and kept.

## 2026-11-28 — Features (`src/features.py`)

- **Time:** two features, `t_round` (seconds since freeze end) and `clock_left` (round clock before a plant, bomb clock after; what players see). Settles the deferred time-feature question.
- **Phase:** one `planted` flag plus `site_a` / `site_b`. A separate phase one-hot would duplicate them.
- **Start equipment fallback:** if `*FreezeTimeEndEqVal` is 0 (parser error in 2 training rounds, both a map's last round), use the first frame's alive equipment instead. Still causal.
- **Frames with 0 CT alive are kept as scored** (0.1% of training frames, all T wins: bomb ticking with nobody to defuse, or the last kill just before `endTick`). The round-end rule stays `tick ≥ endTick`, and the frames are the same for every model.
- History windows are "value now minus value at the latest frame ≥ 2 s / 5 s earlier", counted within the round only. "Seconds since last kill/damage" counts from freeze end until the first event.
- Output: `data/processed/frames_inferno.parquet`, one row per frame (round-end frames included but marked `scored = False`), unscaled.

Still deferred: buy-type cutoffs (per side, from the training-split economy histogram), needed only for the round-type breakdown in evaluation.

## 2026-12-01 — Environment and EDA re-run

- **The virtual environment lives outside the project**, at `~/.venvs/cs-round-forecast`, with a symlink `.venv` in the project root. Python's `venv` refuses to create an environment in a path containing `:` (the folder `Applied AI:ML`), because `:` is the `PATH` separator. Python 3.13.11. Use `.venv/bin/python` or `source .venv/bin/activate`; the symlink is gitignored.
- **Notebook tooling** (`ipykernel`, `nbconvert`) added to `requirements.txt` so notebooks can be run headless (`jupyter nbconvert --execute`).
- **`01_explore.ipynb` now loads the training split only** (205 matches), as required by the 2026-11-28 split decision. Its heat-map cells need ≥ 20 rounds (was 3). The Stage A version's numbers stay in `progress.md`. No change to features or cleaning resulted from the re-run.

## 2026-12-01 — Model 0, Model 1 (LightGBM) and evaluation code

- **Constant = per-frame training CT rate** (mean of `y` over scored training frames), not the per-round rate. Every model trains per frame and unweighted, and the per-frame mean is what minimizes that loss. The per-round rate is recorded next to it in `run_info.json`.
- **LightGBM early stopping and grid selection use validation round-weighted log loss** (the headline metric). Validation frames get weight 1 / (frames in their round), so LightGBM's weighted `binary_logloss` equals it exactly. Training stays unweighted. The GRU will early-stop on the same quantity.
- **LightGBM grid (18 configs, seed 0):** learning rate {0.03, 0.1} × leaves {15, 63, 255} × min child samples {100, 1000, 5000}; up to 5,000 trees, patience 100. Matches the GRU's 18-config budget.
- **Fixed subsampling (feature and bagging fraction 0.8)** so the 5 seeds give different models; without it, LightGBM is deterministic and the seeds would be identical. `deterministic: true`, `force_row_wise: true`; thread count recorded.
- **Seed mean = mean of the 5 seeds' probabilities**, saved as `p` next to `p_seed<k>`.
- **Evaluation details:** probabilities clipped to [1e-7, 1 − 1e-7]; accuracy counts p ≥ 0.5 as a CT call; ECE uses 10 equal-width bins with the same weights as the metric (per frame or round-weighted); round-weighted AUC uses `sample_weight`. Time buckets are 20 s of `t_round`, with 140 s+ pooled. Within a breakdown group, round weights are recomputed on that group's frames.
- **Bootstrap:** 2,000 resamples of test matches (seed 0), percentile 95% CI. Paired: every model is scored on the same resampled matches, and the CI is taken on the difference.
- **One random frame per round** (ESTA-paper comparison): fixed by seed 0 over rounds sorted by `round_key`, so it is the same frame for every model.
- **Frame-set check:** `evaluate` refuses predictions that do not cover exactly the scored frames of the split in `frames_inferno.parquet`.
- **Round-type breakdown (pistol / eco / full buy) is not built yet**: it needs the deferred buy-type cutoffs.

## 2026-12-01 — LightGBM grid stays at 18 configs

- The best config (15 leaves, the smallest in the grid) sits at the grid edge, and config differences on validation (0.4207–0.4386) are about the size of seed differences (0.4207–0.4252) with only 27 validation matches. **Decided: keep the agreed 18-config grid for now**, so LightGBM and the GRU keep comparable tuning budgets. Extending to 4 / 7 leaves can be revisited later; if it is, the GRU budget is reconsidered at the same time.

## 2026-12-01 — Neural models: data, architecture, training (`src/dataset.py`, `src/models/recurrent.py`)

- **Sequences hold scored frames only.** Round-end frames (`tick ≥ endTick`) are always the last frames of a round, so dropping them leaves a prefix and changes nothing for a causal model.
- **Scaling:** per-feature mean / std on the scored training frames (`Scaler`), applied to every split; constant features are only centred. Stored in each run's `run_info.json`.
- **Padding at the end, explicit masks** (no `pack_padded_sequence`). The models are unidirectional, so padding never reaches a real frame's output; the loss and metrics use real frames only. Random batches of 64 rounds are ~35% padding, acceptable on CPU.
- **One class for all three cores** (`SequenceModel`): `Linear(d → 64) + ReLU → core → Dropout → Linear(hidden → 1)`. GRU / LSTM: `layers` deep with dropout between layers; MLP: `layers` × [Linear + ReLU] with dropout between them. So with 2 layers both get dropout between the layers and before the head (decision 8). `h_0 = 0` for every round.
- **Loss:** BCE averaged over the real frames of a batch (per frame, unweighted). **Early stopping** on validation round-weighted log loss, patience 10, max 100 epochs; the best epoch's weights are kept and saved to `checkpoints/seed<k>.pt` (gitignored).
- **The MLP snapshot gets the same 18-config grid** (hidden × layers × dropout) as the GRU.
- **Device: CPU, 4 threads per run** (Apple M4). MPS was slower for this GRU (~18 s vs ~10 s per epoch at hidden 128, 2 layers). GRU and MLP grids run side by side.
- **Reproducibility:** `set_seeds` seeds Python, numpy and torch and turns on deterministic algorithms; the DataLoader shuffles with a seeded generator. Verified: the tuning run and final seed 0 of the same config give identical validation loss.
- **Import order (macOS crash):** ~~torch first~~ superseded 2026-12-03, see below.
- **GRU grid resumed, not restarted (2026-12-02).** The first GRU run stopped after 14 of 18 configs (no process left; likely the Mac slept). `src/train.py --resume` keeps the run directory and skips configs already in `tuning.csv`. This is valid because `train_rnn` re-seeds (`set_seeds(tune_seed)` + seeded DataLoader) at the start of every config, so a config's result does not depend on what ran before it. Cost: the per-epoch tuning histories of the first 14 configs were never written (history.csv was only saved at the end) and are missing from `history.csv`; their final rows in `tuning.csv` are intact. history.csv is now also saved after every config. Long runs go under `caffeinate -i`.
- **torch and LightGBM never share a process (2026-12-03; replaces the 2026-12-01 "import torch first" rule).** Both bundle `libomp` on macOS, and whichever library loads *second* segfaults (exit 139) when it runs parallel code: LightGBM-then-torch-trains crashes (the 12-01 finding), and torch-then-LightGBM-trains crashes too (found when Model 2 crashed). The 12-01 fix had made `baselines.py` import torch first, which broke every LightGBM run after it (Model 1 had been trained before that change). Fix: `baselines.py` no longer imports torch, and `set_seeds` seeds torch only if the caller already imported it. Each branch of `src/train.py` loads only its own library; `tests/test_runtime_isolation.py` checks the LightGBM branch in a subprocess. Re-running Model 1 after the fix reproduced its committed validation scores exactly. Notebooks that need both: use separate processes (e.g. load saved predictions).
- **Model 2 = Model 1's config + the `history` feature group (2026-12-03),** same 18-config grid, seeds and early stopping, so the tuning budget matches Model 1. The README's "kills by each side in the last 10 s" is built as deaths per side in the last 10 s (`ct_deaths_10s`, `t_deaths_10s`); these differ only by suicides and team kills.
- **E6 position features (2026-12-03).** 20 features from the current frame only (`POSITION_FEATURES` in `src/features.py`): per side, over alive players, 3D distance to site A and B (nearest and mean), players within 1,000 units of each site, spread (mean distance to the team centroid), mean horizontal speed, players currently spotted by an enemy; plus the bomb's distance to each site. Choices:
  - **Site centres** are the median plant position per site over the 205 training matches (A 1,542 plants, B 1,572; 99% of plants within 359 / 484 units of the centre). Cached in `data/processed/sites_inferno.json`. No validation or test data is used.
  - **Near radius 1,000 units**, chosen on training frames at 25–30 s: it gives ~2.3 CT near A and ~1.5 near B (the usual 2–2–1 setup), ~0.5 / 0.1 T. 500 was too tight (0.6 / 0.7 CT), 1,250 starts to swallow mid. Well under half the A–B distance (2,970), so no player is near both.
  - `spotters` lists only enemies (3,025 of 3,025 entries checked), so `*_spotted` = alive players seen by at least one enemy. It is sparse (~0.05 per side per frame).
  - A side with nobody alive gets all-zero position features (its alive count already says so). A missing bomb position carries the last known one forward (causal).
  - Rebuilding the parquet left all 52 E1 columns bit-identical (checked against a copy, `frames_inferno_e1.parquet`), so E1 results stand.
  - E6 models get `[frame, context, position]`; history features stay out so E6 compares cleanly with E1.
- **E6 neural models reuse the E1 architectures (2026-12-03, user's choice).** MLP + positions uses the MLP snapshot's chosen 128 × 1 × dropout 0.4; GRU + positions uses the GRU's 256 × 1 × 0.2; 5 seeds each, no grid (~45 min instead of ~5 h). Both neural models are treated alike, so GRU vs. MLP stays fair; LightGBM + positions had its full grid (cheap). If GRU vs. MLP comes out close, the full grid can be run later.
- **E6 full grid as separate runs (2026-12-03).** `mlp_position_grid` and `gru_position_grid` use the same 18-config grid, seeds, optimizer and early stopping as the E1 MLP and GRU, so the tuning budget matches E1 exactly. They are new run names: the E1-architecture runs (`mlp_position`, `gru_position`) stay, so both versions can be reported. Run side by side on CPU under `caffeinate -i`.
- **The grid runs are the reference E6 neural models from Step 7 on (2026-12-03).** They follow the same tuning protocol as E1, so `mlp_position_grid` and `gru_position_grid` are the runs later models (the hybrid) are compared against. The E1-architecture runs stay as the Step 5 record; the two versions differ by less than 0.0005 on test.

## 2026-12-09 — Model 4: hybrid (GRU over positions + feed-forward over the current frame)

- **Architecture (user's choice: memory over positions only).** A GRU branch reads the 20 position features; a feed-forward branch reads the whole current frame (frame + context + position, 49 features). Their outputs are concatenated, then dropout and a linear head. Both branches share hidden / layers / dropout; each starts with Linear(→ 64) + ReLU, like Models 1–3. `src/models/recurrent.HybridModel`.
- **The twin FFNN** (`hybrid_twin`) is the same network with the GRU swapped for feed-forward layers, so hybrid − twin FFNN isolates memory of movement with identical inputs (decision 8's logic). The twin FFNN has no memory (tested).
- **Tuning (user's choice):** the same 18-config grid (hidden 64 / 128 / 256 × layers 1 / 2 × dropout 0 / 0.2 / 0.4), seed 0, then best × 5 seeds, same optimizer and early stopping. Same budget as E1 and E6.
- **Judged against:** its twin FFNN (memory), `gru_position_grid` (0.4167 test; does the split architecture help?), and LightGBM + pos, especially late in the round where the MLP was weak (`findings.md` Step 7).
- **Hardware (user's choice): Colab T4 GPU** via the `colab` CLI (`scripts/colab_train.sh`). The hybrid and the twin FFNN both train on the T4, so their comparison stays like-for-like. GPU and CPU runs are not bit-identical, so earlier CPU runs are compared on their saved predictions, not retrained. cuDNN is set to deterministic, with `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Device and GPU name are saved in `run_info.json`.
- **Grid-edge check for the hybrid (2026-12-09, user's choice).** Both grid winners sat at hidden 64, the grid's smallest value. `hybrid_small` / `hybrid_twin_small` run hidden 16 / 32 × layers 1 / 2 × dropout 0 / 0.2 / 0.4 (12 configs, then best × 5 seeds), same everything else, on the T4. They are an extra check reported next to the main runs: the main hybrid comparison stays the 18-config grid, so its tuning budget still matches the other models.
- **E3, LSTM, two versions (2026-12-09, user's choice).** `lstm` (frame + context, vs. the E1 GRU) and `lstm_position_grid` (+ positions, vs. `gru_position_grid`), same 18-config grid and seeds as their GRU counterparts. They train on the Colab T4, while both GRUs ran on CPU. GPU and CPU agreed to about 1e-4 in the benchmark, far below the GRU-vs-MLP gaps, but this hardware difference is noted with the results.
- **Colab uploads in 2 MB parts (2026-12-09).** A second T4 VM (other region) timed out even on 8 MB parts; 2 MB parts take ~12 s each (~12 min for the 115 MB bundle).

## 2026-12-16 — Last experiment: contact features for the hybrid (written before training)

- **Why (user's choice):** the hybrid ties GRU + pos. This checks whether it was short of information: positions describe each team separately, and nothing says where the teams are relative to each other or to the bomb.
- **9 contact features**, current frame only, alive players only (`CONTACT_FEATURES` in `src/features.py`): closest CT–T distance; per side, mean distance to the nearest enemy, players within 1,000 units of an enemy, players facing their nearest enemy (horizontal angle ≤ 15°), and distance from the bomb to the side's closest player.
  - Distances are 3D straight lines, so they ignore walls. They are capped at 5,000 units, which is also the value when a side has nobody alive (far = no contact; 0 would mean touching).
  - `viewX` is the yaw in degrees, counter-clockwise from +x: on 855 gun kills from 5 training demos, the attacker's yaw is a median 0.6° from the direction to the victim.
  - A missing bomb position carries the last known one forward, as for positions.
- **Alternatives not picked:** weapon features (overlap with equipment value) and action flags such as defusing / blinded (rare).
- **Runs:** `hybrid_contact` and `hybrid_twin_contact`: same split, 18-config grid, 5 seeds, optimizer and early stopping as `hybrid` / `hybrid_twin`, on a Colab T4. The memory branch reads position + contact (29 features), the feed-forward branch everything (58).
- **Success rule, fixed now:** contact helps if the 95% paired-bootstrap CI of (`hybrid_contact` − `hybrid`) test round-weighted log loss lies entirely below 0. It counts as solid only if validation also improves. `hybrid_contact` − `hybrid_twin_contact` shows whether memory plays a part.
- **Caveat:** the test split has been used for many comparisons by now, so a borderline result is weak evidence.
- **Naming (2026-12-16, user's choice):** the hybrid's no-memory control is called the **twin FFNN** in all docs, the report, figures and the deck. Run names and configs keep `hybrid_twin*`, because saved results depend on them.

## 2026-12-16 — 5-fold cross-validation of the six key models (written before training)

- **Why (user's choice):** validation has only 27 matches, and the GRU + pos vs. MLP + pos gap shows on test but not on validation. CV scores every one of the 232 train + validation matches while held out.
- **Models:** `lgbm_snapshot`, `mlp_snapshot`, `gru`, `lgbm_position`, `mlp_position_grid`, `gru_position_grid`. Not included: hybrid / twin FFNN and LSTM (same memory question), history features, the constant and the contact runs.
- **Folds:** 5, by match, stratified by subset × CT-win-rate tercile (as in the main split), seed 0, the same for every model and seed (`data/processed/cv_folds.csv`). **The 57 test matches are never loaded into training or scoring.**
- **Early stopping** uses ~10% of matches taken from the training folds, not the held-out fold. Scalers are fit on the remaining training matches only.
- **Hyperparameters are frozen** at each model's grid winner (`configs/cv.yaml`); no new search. Those were picked on 27 of the 232 matches, so CV scores may be slightly optimistic for every model. The bomb-site centres come from the 205 original training matches, so a fold's held-out matches contributed to them; they use no round results.
- **3 seeds (0, 1, 2)** per fold, averaged before scoring.
- **Rules, fixed now:** a difference counts if the 95% paired match-bootstrap CI of round-weighted log loss on the held-out predictions excludes 0. Memory: GRU − MLP and GRU + pos − MLP + pos. Model family: MLP and GRU − LightGBM, with and without positions. Positions: each model with − without. The bootstrap does not capture that the folds' training sets overlap, so a CI that only just excludes 0 is weak evidence.
- **Hardware:** the two GRUs on a Colab T4, the other four on the Mac CPU (GPU and CPU agreed to about 1e-4 before).
- **Naming (2026-12-16, user's choice):** the report, its figures and the deck say **FFNN** instead of MLP. Run names, code and the earlier logs keep `mlp` / MLP; they mean the same model.

## 2026-12-16 — Cross-round GRU (exploratory; written before training)

- **What (user's choice; a deliberate exception to design rule 2):** GRU + pos whose hidden state is carried through the whole match instead of being reset every round. GRU only. Everything else in the project keeps the per-round reset. Branch `cross-round-gru`; `main` is tagged `before-cross-round-gru`.
- **How:** one sequence per match = its scored frames in order (1,961–8,605 frames). The state starts at zero for each match. Training runs through 16 matches in parallel in chunks of 1,024 frames (about 5 rounds): gradients flow within a chunk, and the state is carried, without gradient, into the next one. That is about as many rounds per update (~80 vs. 64) and updates per epoch (~90 vs. 85) as the per-round GRU.
- **Causal:** round-end frames are still excluded. The result of an earlier round reaches the model only through the next round's score, after it is known.
- **Same as `gru_position_grid`:** inputs, 18-config grid on validation, 5 seeds, optimizer, early stopping. Then CV on the same folds with the winning settings, 3 seeds.
- **Rule, fixed now:** cross-round memory helps if the 95% paired CI of (`gru_match` − `gru_position_grid`) **in CV** lies entirely below 0. Test is reported next to it, as a check on direction.
- **Limits:** a gain would compare a GRU that sees earlier rounds with models that do not, so it would not show that memory beats hand-made summaries of earlier rounds. The batching also differs (whole matches instead of shuffled rounds), so a loss could come from harder training rather than from the memory.
