# Progress

## Current status

- **Stage:** C (models). Model 0 (constant) and Model 1 (LightGBM snapshot) trained and scored; evaluation code done.
- **Done:** schema, EDA (training split), pre-model decisions, load / clean / split / features, `src/evaluate.py`, `src/train.py`, Models 0 and 1 (LightGBM), 27 unit tests
- **Waiting on:** nothing
- **Next step:** `src/dataset.py` (padding, masks, scalers fit on train) → MLP snapshot and GRU in `src/models/recurrent.py`; Model 2 (LightGBM + history features) is a config change

## Open questions

None open. Settled questions, with dates (details in `decisions.md`):

1. ~~Freeze time has no frames.~~ Decided 2026-11-28: not modeled.
2. ~~Which "start-of-round equipment value"?~~ Decided 2026-11-28: `*FreezeTimeEndEqVal`.
3. ~~Stage A demos outside train.~~ Decided 2026-11-28: pinned to train.
4. ~~LightGBM's best config sits at the grid edge.~~ Decided 2026-12-01: keep the agreed 18-config grid (see `decisions.md`).

## Log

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
