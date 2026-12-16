# CS640 Mini-Project 2 — Does Memory Help? Round Win Probability in Professional CS:GO

| Field | Response |
|---|---|
| **Student Name** | Samrat Raj Sharma |
| **Date** | 12/10/2026 |
| **Dataset / Task Name** | ESTA (CS:GO demos), map Inferno — frame-by-frame round win probability |
| **Notebook / Repository Link** | https://github.com/SamratRaj01/cs-round-forecast (EDA: `notebooks/01_explore.ipynb`; all results: `results/`) |

---

## 1. Assignment Overview

During a round of Counter-Strike, broadcasts and analysts show a live estimate of who will win it. This project builds that estimate for professional matches on the map Inferno. Every half second it outputs P(CT wins this round | everything seen so far). Each prediction is about the whole round (who will win it), but a new one is made at every frame, so a typical round gets about 200 of them. Scores are averaged within each round first, so every round counts equally. The project then asks one question: **does remembering how the round has gone so far make the estimate better than looking only at the current moment?**

The comparison is a **snapshot model** (LightGBM), which sees only the current frame, against a **recurrent network** (GRU), which reads every frame of the round so far. The same disciplined workflow as Module 1 is applied at a larger scale: a fixed match-level split, a success criterion written down before training, a constant baseline, controlled improvements, a leakage checklist, error analysis and an experiment log.

**Scope note.** The headline result is the pre-registered comparison GRU vs. LightGBM (§7). To find out *why* the GRU wins, it is followed by controls: a feed-forward neural network with no memory (the FFNN snapshot; run names use `mlp`), hand-made history features, player-position features, an LSTM and a hybrid model. A 5-fold cross-validation of the six key models then checks whether the conclusions hold on more matches. Experiments that were planned but not run are listed in §11.

## 3. Workflow Completed

- Selected a public dataset (ESTA) and one map (Inferno: 289 professional matches, 7,647 rounds, 1.55 million frames).
- Defined the task: **probabilistic binary classification per frame.** Target = the round's winner, broadcast to every frame of the round.
- Built the inputs: 22 current-frame features, 7 round-context features, 12 hand-made history features and 20 player-position features.
- Built baselines: a **constant** (training CT win rate) and a **LightGBM snapshot**.
- Chose the validation design before training: a **70 / 10 / 20 split by match**, stratified. The primary metric is **round-weighted log loss**. Comparisons use **paired bootstrap CIs over test matches**, and the success criterion was fixed in advance.
- Tested the main improvement (memory: GRU) and seven follow-ups (FFNN control, history features, positions, LSTM, hybrid, contact features and a GRU whose memory spans the whole match), all with the same tuning budget, 5 seeds each.
- Cross-validated the six key models over the 232 training and validation matches (§7), leaving the test matches out.
- Checked leakage (§8), overfitting, calibration and accuracy over time. Plotted the model's probability across real test rounds (§9).
- Logged every experiment (§10). There are 71 unit tests (split, cross-validation folds, labels, round-end exclusion, padding masks, causality).

---

## 4. Dataset and Task Description

| Prompt | Student Response |
|---|---|
| Dataset source or URL | ESTA: Esports Trajectories and Actions (Xenopoulos & Silva, 2022), https://github.com/pnxenopoulos/esta, CC BY-SA 4.0. One compressed JSON per map demo, parsed by the `awpy` library. |
| Who collected it? What does it represent? | Researchers parsed public demo recordings of professional CS:GO matches (Jan 2021 – May 2022), both LAN events and online play. Every demo holds the full game state sampled about twice a second: each player's position, health, armor, equipment, plus the bomb, smokes, fires and the round clock. |
| Number of instances | Inferno only: 289 matches (124 LAN, 165 online) → 7,647 rounds → 1.55 M frames, 1.47 M of them scored (round-end frames removed). Split: train 205 matches / 5,435 rounds / 1.05 M frames; validation 27 / 707 / 135 k; test 57 / 1,505 / 287 k. |
| Input features | **Current frame (22):** time since round start, clock (bomb timer after a plant), bomb planted and site, bomb carrier alive and in a bomb zone, smokes, fires, and per side: players alive, total HP, armor, helmets, equipment value, utility; CT defuse kits. **Round context (7):** round number, score, half, overtime, both teams' equipment value at the end of freeze time. **History (12, Model 2 only):** HP and alive changes over the last 2–5 s, time since the last kill or damage, deaths in the last 10 s, grenades thrown so far. **Positions (20, from E6):** per side, distance to sites A and B (min, mean), players near each site, team spread, speed, players spotted; plus bomb distance to each site. |
| Target / output variable | `y` = 1 if CT won the round, 0 if T won. Every frame of a round gets the round's result. The model outputs P(y = 1) at every frame. |
| Task type | Binary classification with probabilistic output, evaluated per frame. The sequence models read the whole round so far. |
| Operational context | Live win-probability graphics for broadcasts. Analysts reviewing which moments swung a round. Coaches looking at how often a given situation is actually won. The output is used as a **probability**, so calibration matters more than a 0.5 decision. |
| Known dataset issues | **Labels are round-level**: early frames of a round carry a lot of irreducible noise. **Unequal round lengths** (median 198 scored frames, max 312): long rounds dominate per-frame averages, hence round weighting. **Correlated frames**: frames in one round, and rounds in one match, are not independent, hence the match-level split and match bootstrap. **No freeze-time frames** in ESTA. **Parser quirks** found during EDA: the bomb-zone flag is set only for the bomb carrier, team equipment includes dead players, player order is shuffled between frames, `ping` reveals LAN vs. online (excluded), and a few plants are logged after the round end (handled). Details in `docs/schema.md`. |

**Class balance.** CT won 51.7% of training rounds, 49.1% of validation rounds and 49.4% of test rounds. By frames the split tilts toward T (47.6% / 44.6% / 44.7% CT), because rounds T wins after a plant run longer. The classes are balanced enough that accuracy and F1 are meaningful secondary metrics (§7).

![Example rounds from the EDA](../results/figures/eda/07_example_rounds.png)

*Figure 1 — Example rounds from the training split (EDA). Alive counts and equipment drive most of the outcome. The open question is whether the path of the round adds anything.*

---

## 5–6. Baseline and Validation Plan

**Baselines.**

| # | Model | What it sees | Role |
|---|---|---|---|
| 0 | Constant | nothing: always the training CT win rate (0.476 per frame) | "no information" floor |
| 1 | **LightGBM snapshot** | current frame + round context (29 features) | the strong memoryless baseline |

**Validation design** (all fixed before any model was trained; `docs/decisions.md`, 2026-11-28):

- **Split by match, never by round.** 70 / 10 / 20 of the 289 matches, stratified by LAN / online and by the match's CT win rate, seed 0, saved once and used by every model and seed. Rounds of one match never appear in two splits (unit-tested).
- **One round = one sequence.** The recurrent models start with a fresh hidden state every round (one exploratory run in §10 lifts this). Round context (score, economy) is given as per-frame input to every model, never carried over in the hidden state.
- **Round-end frames are excluded** from training and scoring. All models are scored on **exactly the same test frames** (checked in code).
- **Primary metric: round-weighted log loss.** Average log loss within each round, then across rounds, so a 150-second round does not count five times as much as a 30-second one. Per-frame log loss, Brier score, ECE (10 bins), AUC, accuracy and F1 are also reported.
- **Uncertainty:** 95% CIs from a bootstrap that resamples **test matches** (B = 2,000). Model differences use a **paired** bootstrap: both models are scored on the same resampled matches.
- **Seeds and tuning:** every trained model gets the same budget: an 18-configuration grid chosen on validation with seed 0, then the best configuration trained with 5 seeds. Predictions are averaged over the seeds.
- **Success criterion (H1), fixed before training:** *memory helps* if the 95% paired-bootstrap CI of (GRU − LightGBM) round-weighted log loss lies entirely below 0.

- **Cross-validation, added at the end as a robustness check:** 5 folds by match over the 232 training and validation matches, stratified like the main split and identical for every model. Settings are frozen at each model's grid winner, early stopping uses a separate ~10% of the training matches, and 3 seeds are averaged. The 57 test matches are not used. The models, folds and decision rules were fixed before these runs.

**Baseline results (test):**

| Model | Round-weighted log loss [95% CI] | Brier | AUC | Accuracy | Macro F1 |
|---|---|---|---|---|---|
| Constant | 0.6937 [0.6906, 0.6969] | 0.250 | 0.500 | 50.6% | 0.336 |
| LightGBM snapshot | **0.4299** [0.4160, 0.4429] | 0.143 | 0.876 | 77.6% | 0.776 |

LightGBM beats the constant by 0.264 [0.251, 0.278]. Its tuned configuration is 15 leaves, learning rate 0.1, min 1,000 frames per leaf. The large leaves suit strongly correlated frames. Its most important features by gain are CT equipment value (20%), T armor, T equipment, T alive and CT armor.

---

## 7. Improvement Attempt

**Main improvement: add memory (GRU).** The GRU reads the frames of the round so far and outputs a probability at every frame. Inputs are the same 29 features as LightGBM, scaled with training-set statistics only. Architecture: Linear(29 → 64) + ReLU → GRU → dropout → linear head. The grid covered hidden size {64, 128, 256}, layers {1, 2} and dropout {0, 0.2, 0.4}; the best was 256 × 1 × 0.2. Training uses Adam with lr 1e-3, masked binary cross-entropy over padded batches of 64 rounds, gradient clipping, and early stopping on validation round-weighted log loss.

**Result: H1 is met, but memory is not the reason.**

| Paired difference (test) | Estimate | 95% CI |
|---|---|---|
| **GRU − LightGBM snapshot** (pre-registered H1) | **−0.0068** | **[−0.0119, −0.0017]** |
| FFNN snapshot − LightGBM snapshot | −0.0070 | [−0.0122, −0.0019] |
| GRU − FFNN snapshot (memory only) | +0.0001 | [−0.0015, +0.0019] |

The CI lies below 0, so H1 holds as written. The **FFNN snapshot** is the same network with the GRU replaced by feed-forward layers, so it has no memory at all. It gains the same amount over LightGBM, and GRU − FFNN is zero. **The gain comes from switching to a neural model, not from remembering the round.** This is why the FFNN control was planned from the start: GRU − LightGBM mixes two changes, and GRU − FFNN isolates memory.

**Follow-up improvements** (each a feature or model change, same split, budget and seeds):

| Change | Question | Result (test, paired) |
|---|---|---|
| **Hand-made history features** (LightGBM + 12 features) | Does simple history help a snapshot model? | −0.0009 [−0.0031, +0.0011]: no. The features carry signal on their own (AUC 0.51–0.61) but nothing the current frame lacks. |
| **Player positions** (+20 features, all models) | Does movement information help? | **Yes, for every model:** LightGBM −0.0037, FFNN −0.0044, GRU −0.0064, all CIs below 0. |
| **GRU vs. FFNN with positions** | Does memory help once positions are known? | −0.0019 [−0.0034, −0.0003] on test, but −0.0006 [−0.0032, +0.0021] on validation: does not replicate. |
| **LSTM** (instead of GRU) | Does the recurrent cell matter? | No. LSTM = GRU = FFNN without positions (0.4231 / 0.4231 / 0.4230). With positions the LSTM is level with the FFNN (−0.0002), not the GRU. |
| **Hybrid** (GRU over positions + feed-forward over the current frame) vs. the **twin FFNN** (same network without memory: GRU swapped for feed-forward layers) | Does memory of movement specifically help? | −0.0015 [−0.0031, +0.0000] on test, +0.0001 on validation: no. The hybrid ties GRU + pos overall. |

**All models (test, 5-seed means; accuracy and F1 at threshold 0.5, round-weighted):**

| Model | Log loss | Brier | ECE | AUC | Accuracy | F1 (CT) | Macro F1 |
|---|---|---|---|---|---|---|---|
| Constant | 0.6937 | 0.250 | 0.017 | 0.500 | 50.6% | 0.000 | 0.336 |
| LightGBM snapshot | 0.4299 | 0.143 | 0.021 | 0.876 | 77.6% | 0.778 | 0.776 |
| LightGBM + history | 0.4290 | 0.143 | 0.023 | 0.877 | 77.8% | 0.780 | 0.778 |
| FFNN snapshot | 0.4230 | 0.142 | 0.010 | 0.878 | 78.1% | 0.788 | 0.780 |
| GRU | 0.4231 | 0.142 | 0.015 | 0.877 | 77.9% | 0.784 | 0.778 |
| LSTM | 0.4231 | 0.142 | 0.017 | 0.878 | 77.9% | 0.784 | 0.779 |
| LightGBM + pos | 0.4262 | 0.143 | 0.020 | 0.876 | 77.7% | 0.777 | 0.777 |
| FFNN + pos | 0.4186 | 0.140 | 0.012 | 0.881 | 78.4% | 0.791 | 0.784 |
| **GRU + pos** | **0.4167** | 0.139 | 0.009 | 0.881 | 78.2% | 0.789 | 0.782 |
| LSTM + pos | 0.4184 | 0.140 | 0.011 | 0.881 | 78.2% | 0.790 | 0.781 |
| Twin FFNN (hybrid without memory) | 0.4184 | 0.140 | 0.010 | 0.881 | 78.3% | 0.789 | 0.783 |
| Hybrid | 0.4168 | 0.139 | 0.009 | 0.881 | 78.5% | 0.793 | 0.784 |

Accuracy and F1 rank the models in roughly the same order as log loss, but they cannot separate them: all trained models lie within 1 point of each other, and paired accuracy differences are not significant. Log loss is the right primary metric because it scores the probability itself, which is what a win-probability graphic shows.

![Paired differences](../results/figures/report/paired_overview.png)

*Figure 2 — The twelve key paired comparisons (95% match-bootstrap CIs, test filled, validation hollow). Model family and features move the score. Every memory comparison straddles 0 on validation.*

**Cross-validation check.** The validation split has only 27 matches, so differences of about 0.002 are hard to judge on it. Cross-validation scores all 232 training and validation matches (6,142 rounds) while they are held out:

| Model | CV log loss [95% CI] | CV accuracy |
|---|---|---|
| LightGBM snapshot | 0.4520 [0.4449, 0.4591] | 76.0% |
| FFNN snapshot | 0.4445 [0.4373, 0.4515] | 76.6% |
| GRU | 0.4455 [0.4384, 0.4528] | 76.5% |
| LightGBM + pos | 0.4474 [0.4406, 0.4544] | 76.1% |
| **FFNN + pos** | **0.4393** [0.4324, 0.4463] | 76.7% |
| GRU + pos | 0.4407 [0.4335, 0.4478] | 76.6% |

| Claim | Paired difference (CV) | Folds that agree | Holds? |
|---|---|---|---|
| Neural models beat LightGBM | FFNN −0.0075 [−0.0102, −0.0047]; GRU −0.0064 [−0.0094, −0.0035] | 5 of 5 | **Yes** (with positions too: −0.0081 and −0.0068) |
| Positions help | LightGBM −0.0045, FFNN −0.0052, GRU −0.0049; all CIs below 0 | 5 of 5 | **Yes** |
| Memory helps | GRU − FFNN +0.0011 [−0.0001, +0.0022]; with positions +0.0014 [+0.0005, +0.0023] | 1 of 5 | **No** |

The small test advantage of GRU + pos over FFNN + pos (−0.0019) does not survive: in cross-validation the GRU is slightly *worse*. That gap is tiny, and the bootstrap does not account for the folds sharing training matches, so the safe reading is "no overall benefit from memory", not "memory hurts". All six models score about 0.02 worse than on test, which suggests the test matches are somewhat easier; models should be compared within one evaluation, not across the two.

**Decision.** For live win probability on Inferno, **use FFNN + pos**. It is best in cross-validation (0.4393), within 0.002 of GRU + pos on test (0.4186 vs. 0.4167), and simpler and cheaper. Memory does not pay off over the whole round. The one place GRU + pos is the better choice is after two minutes (§9).

---

## 8. Leakage Checklist

| Checklist item | Answer | Explanation |
|---|---|---|
| Did I split the data before fitting preprocessing? | **Yes** | The split is fixed first (`data/processed/split.csv`). The neural scalers are fit on training frames only (unit-tested). Bomb-site centres for the position features come from training-split plants only. |
| Are duplicate / near-duplicate records present across train/test? | **No** | The split is by match, so frames and rounds of one match never cross splits (unit-tested). All 289 `matchId`s are distinct, with one Inferno demo each. Five team-pair rematches at the same event are different matches on different dates. |
| Does any feature contain future information unavailable at prediction time? | **No** | All features at frame t use frames 1..t only. A unit test changes future frames and checks that past features and past predictions do not move. The recurrent models are unidirectional, padding sits at the end and is masked, and "planted" means planted *before* the round end tick. |
| Is the target indirectly encoded in one or more features? | **No, after two fixes** | Round-end frames, after the winner is known, are excluded from training and scoring. `ping` was dropped because it reveals LAN vs. online. Frames where all of one side is dead are kept: that is real game state, not a leak. |
| For time-based data, did I preserve chronological order? | **Within rounds, yes** | Models are causal within a round. The split is by match rather than by date; all three splits cover Jan 2021 – May 2022, so there is no shift between them to exploit. A date-based split would be a further check (§11). |
| Did I avoid repeatedly tuning decisions on the final test set? | **Yes** | All grid search and early stopping use validation only. The success criterion and the tuning budget were fixed before training. Test was used for reporting, and the follow-up comparisons were also checked on validation or in cross-validation. The test set was reused for several follow-ups, including a contact-features experiment that did not improve the hybrid (§10), so small test differences are weak evidence on their own. |
| For document-based projects, could related chunks appear in both dev and eval sets? | **N/A** | Not a document task. The analogue, rounds of one match in two splits, is ruled out by the match split. |
| Did I document any unresolved leakage concern? | **One, minor** | Validation was used both for early stopping and for model selection, so validation scores are optimistic by about 0.007–0.011 (§9). Test is unaffected. |

---

## 9. Error Analysis

Model analyzed: **GRU + pos** (best log loss), against FFNN + pos and LightGBM + pos on the same test frames.

**Where in the round the error is.** Early in a round the outcome is genuinely uncertain, and late it is nearly settled:

| Seconds into round | 0–20 | 20–40 | 40–60 | 60–80 | 80–100 | 100–120 | 120–140 | 140+ |
|---|---|---|---|---|---|---|---|---|
| Test rounds reaching it | 1,505 | 1,504 | 1,453 | 1,310 | 1,089 | 742 | 326 | 100 |
| GRU + pos | 0.590 | 0.520 | 0.444 | 0.370 | 0.263 | 0.171 | 0.110 | **0.067** |
| FFNN + pos | 0.589 | 0.521 | 0.444 | 0.370 | 0.266 | 0.180 | 0.122 | **0.110** |
| LightGBM + pos | 0.595 | 0.528 | 0.448 | 0.377 | 0.272 | 0.173 | 0.122 | 0.071 |

Accuracy follows the same path: about 64% in the first 10 s, 80% at 60 s, 92% at 100 s and about 97% after 140 s, for every model. By phase, live play scores 0.486 and post-plant 0.171 (GRU + pos).

- **The first 20 seconds are the hard part, and no model fixes it.** At 0.59 log loss, the models know little more than the economy and the score. This looks like the noise floor of a round-level label rather than a modeling failure.
- **The GRU is at its best after two minutes.** This is the one part of the round where GRU + pos beats FFNN + pos on both cross-validation and test (Figure 3).

![Where the GRU is better](../results/figures/report/late_rounds.png)

*Figure 3 — GRU + pos minus FFNN + pos by time into the round, with 95% match-bootstrap CIs. Below 0 = GRU better. Grey = the buckets where both evaluations favour the GRU.*

| GRU + pos compared with | Seconds | Cross-validation | Test |
|---|---|---|---|
| FFNN + pos | 120–140 | −0.0082 [−0.0138, −0.0029] | −0.0113 [−0.0196, −0.0037] |
| FFNN + pos | 140+ | −0.0141 [−0.0256, −0.0034] | −0.0429 [−0.0841, −0.0145] |
| LightGBM + pos | 120–140 | −0.0077 [−0.0143, −0.0010] | −0.0120 [−0.0215, −0.0026] |
| LightGBM + pos | 140+ | +0.0016 [−0.0161, +0.0209] | −0.0045 [−0.0225, +0.0151] |

- **Why that does not make it the best model overall:** only 21% of rounds last past 120 s, and in cross-validation the GRU is slightly worse during the first 80 s, which nearly every round has.
- **How far to trust it:** the late-round split was examined after the main results, without a rule fixed in advance, and eight time buckets were compared. It does appear on two separate sets of matches. It may also not be memory alone: the tuned GRU has about ten times as many parameters as the tuned FFNN (78,000 vs. 7,400), and after 140 s it is only level with LightGBM + pos, so part of the gap is the FFNN handling rare, long rounds badly.

**Where the misses concentrate.** Taking the side with P ≥ 0.5 as the call, GRU + pos names the wrong winner for 22% of play (round-weighted). Those misses are not spread evenly:

![Where the model misses](../results/figures/report/misses.png)

*Figure 4 — How often GRU + pos calls the wrong winner on the test set, by time into the round, difference in players alive, and which team started the round with more equipment ("roughly even" = gap under $5,000). Dashed line: overall rate. Numbers in `results/metrics/report/misses.csv`.*

- **Most misses happen while the round is still level.** Moments with equal players alive are 51% of play but 75% of all wrong calls. With a lead of two or more players, the model is wrong only 3% of the time.
- **Most misses are early.** 59% of wrong calls fall in the first 40 seconds.
- **The worst misses are upsets.** Rounds won by the team with clearly less equipment (a gap of $5,000 or more) are 15% of rounds but 28% of the total loss, and the model calls them wrong 52% of the time. In the worst round, CT started with $2,450 of equipment against $22,700 and still won by defusing (the retake in Figure 5).
- **The models miss the same rounds.** Of GRU + pos's worst 150 rounds (10%), 95% are also among FFNN + pos's worst and 94% among the hybrid's; LightGBM + pos shares 74%. Memory does not rescue them.

Much of this looks like real unpredictability, because the probabilities are honest: when the model is 70–80% confident, it is right 77% of the time. Some misses may still be avoidable with information the team totals hide, such as who holds which weapon and how much health each player has left. That was not tested (§11).

**Calibration.** All neural models are well calibrated (ECE 0.009–0.017). LightGBM is slightly overconfident (ECE 0.020–0.023). Reliability diagrams are in `results/figures/compare_*`.

**Overfitting.** The neural models score *better* on test than on train (GRU: train 0.430, test 0.423) which shows no sign of overfitting. Part of that gap is probably that the test matches are easier, as the cross-validation scores suggest (§7). LightGBM + pos fits the training set more closely (train 0.387 → test 0.426) but still generalizes. Validation is 0.007–0.011 optimistic for every trained model because it was used for selection, and 0 for the constant.

**Case studies.** Four test rounds, each picked by a fixed rule (`results/metrics/report/case_rounds.csv`):

![Case-study rounds](../results/figures/report/case_rounds.png)

*Figure 5 — P(CT wins) through four test rounds for LightGBM + pos, FFNN + pos and GRU + pos. Faint step lines are players alive (right axis); grey = bomb planted.*

- **Typical** (round log loss at the median): the CT probability falls in steps as CT players die, and is already below 1% when the bomb is planted. All three models track the kills almost identically.
- **Upset** (the lowest probability ever given to an eventual winner, 0.4%): one CT player clutches a defuse. Both neural models give CT under 5% from 50 to 81 s, and LightGBM from 54 to 78 s. Memory does not help. Nothing in the game state shows the coming clutch until the kills happen.
- **Retake**: all three models keep CT at 11% or less until 90 s, and mostly under 5%. A fast retake after the plant then turns the round. All models react within a frame or two of the kills. LightGBM lags slightly at the turn.
- **Save** (bomb explodes with all five CTs alive): the CTs chose not to fight. The neural models have CT under 5% within 10 s, because the equipment values show an economic save. LightGBM starts at 23% and only falls below 5% after 58 s.

**Lesson.** The models' errors are **reaction-limited, not memory-limited**. They are wrong when the decisive event (a clutch, a multi-kill) has not happened yet, and every model updates at the same moment once it does. To predict *before* the kill, a model would need information ESTA's frames do not carry well: aim, crosshair placement, sound, or exact player-vs-player duels.

---

## 10. Experiment Log

| Experiment | Change made | Hypothesis | Result (test, round-weighted log loss) | Decision / lesson |
|---|---|---|---|---|
| **M0** | Constant (training CT rate) | Establish the floor | 0.6937 | Every model must beat this. |
| **M1** | LightGBM snapshot, 18-config grid | Strong memoryless baseline | 0.4299; −0.264 vs. M0 | Baseline for H1. Economy features dominate. |
| **FFNN** | Neural snapshot (GRU core → feed-forward) | Control: same family, no memory | 0.4230; −0.0070 vs. M1 | Neural models beat trees on their own. |
| **M3 (E1)** | GRU over frames so far | H1: memory beats the snapshot | 0.4231; −0.0068 [−0.0119, −0.0017] vs. M1 | **H1 met as written**, but GRU − FFNN = +0.0001: the gain is the model family. |
| **M2 (E1)** | LightGBM + 12 history features | H3: hand-made history captures part of it | 0.4290; −0.0009 (n.s.) | History is redundant given the current frame. |
| **E2** | Breakdown by time and phase | H2: memory gap largest mid-round and post-plant | GRU ≈ FFNN in every bucket up to 140 s | H2 not supported. |
| **E6** | +20 position features, all models (E1 architectures, then full grid) | Movement information helps | All improve (−0.004 to −0.006); GRU + pos 0.4167 best | **Keep positions.** Retuning changed < 0.0005. |
| **E6 memory** | GRU + pos vs. FFNN + pos | Memory helps once positions are known | −0.0019 on test, −0.0006 (n.s.) on val | Does not hold up in CV (below). |
| **M4** | Hybrid: GRU over positions + feed-forward over the frame; vs. its twin FFNN (same network without memory) | Memory of movement specifically | 0.4168 vs. 0.4184 for the twin FFNN; −0.0015 test, +0.0001 val | No gain. Ties GRU + pos. |
| **M4 edge** | Hybrid grid at hidden 16 / 32 (winners sat at 64) | Is the grid cut off too early? | Val level (0.4100); test 0.0018 worse | Grid is flat; test noise ≈ 0.002 between equal validation picks. |
| **E3** | LSTM instead of GRU, with and without positions | Cell type matters | LSTM 0.4231 (= GRU); LSTM + pos 0.4184 (≈ FFNN + pos) | Cell type does not matter. The GRU + pos edge does not replicate. |
| **Contact features** | +9 features for the hybrid and its twin FFNN: distances between the teams and to the bomb, and players facing an enemy | More information about the current moment lifts the hybrid | Hybrid 0.4171 vs. 0.4168 without: +0.0003 [−0.0014, +0.0020] | Did not improve the hybrid, so not used. The twin FFNN gained slightly (−0.0022 [−0.0037, −0.0006]); a secondary comparison. |
| **CV** | 5-fold cross-validation of the six key models, frozen settings, 3 seeds | The three main claims hold across all 232 training and validation matches | FFNN + pos best (CV 0.4393); GRU + pos − FFNN + pos +0.0014 [+0.0005, +0.0023] | Model family and positions confirmed in 5 of 5 folds. No overall gain from memory. |
| **Late rounds** | GRU + pos vs. FFNN + pos by time, on CV and test (exploratory) | Memory pays off in long rounds | 120–140 s: −0.0082 (CV), −0.0113 (test) | GRU better after two minutes, in about 1 round in 5. |
| **Cross-round GRU** | GRU + pos with its memory carried through the whole match instead of reset every round | The per-round reset holds the GRU back | vs. GRU + pos: −0.0007 [−0.0018, +0.0005] in CV, +0.0010 [−0.0004, +0.0024] on test | No measurable difference, so the reset stays. Score and economy already carry over as inputs. |

**Conclusion.** On Inferno, once the current frame and the round context are known, **remembering the round gives no overall benefit**. Learned memory (GRU, LSTM, hybrid) and hand-made memory (history features) both fail to help. The two changes that do help are **switching from trees to a neural network** (−0.007) and **adding player positions** (−0.004 to −0.006). The pre-registered criterion was met, but only the FFNN control showed what it actually measured. Without that control, the headline would have been wrong. The GRU, FFNN, LightGBM and position results held up in cross-validation. Carrying the GRU's memory across rounds made no measurable difference either. The one exception is late in long rounds: after two minutes the GRU predicts better on both cross-validation and test, which is a lead worth testing properly (§11).

---

## 11. Future Work

- **Error-driven features (first priority).** With more time, I would study the missed rounds in §9 in detail and build features for what they have in common. The two clearest targets are upsets and level-player situations. Candidate features are each player's weapon and health, and which individual matchups are likely. The patterns would be looked for in training and validation rounds only, so that the test set stays a fair check of whether the new features help.
- **A proper test of late rounds.** Compare a GRU and an FFNN of equal size on rounds that last past two minutes, with the rule fixed in advance and more maps for data. This would show whether the late advantage is memory or just a larger network.
- **E5 — GRU without round context.** If score and economy are removed from the input, does memory start to matter? The GRU could infer the economy from the early frames. This tests whether memory is redundant only because context is given explicitly.
- **E4 — Round context as the GRU's initial state** instead of a per-frame input.
- **Other maps (E7/E8).** Inferno has its own layout and pace. Repeat E1 on Mirage, then one model for all maps with a map embedding.
- **Richer per-player inputs.** A set or attention encoder over the ten players (positions, weapons, view direction) instead of team summaries. Duels and crossfires may be where both memory and position information really live.
- **Date-based split** as a robustness check against meta changes over the 17 months.
- **Uncertainty-aware outputs** (for example, calibrated intervals) for a broadcast graphic.

---

## 12. Self Capstone (Changes as project moves forward)

The most transferable lesson from this project is **the control model**. The pre-registered test was passed, but only the FFNN snapshot, the same network without memory, showed that the gain came from the model family and not from the idea being tested. For the team capstone, every "our new component helps" claim should come with the closest model that lacks only that component, trained under the same budget. **Validation design** carries over directly: split by the unit that is truly independent (here matches, not rounds or frames), weight results so long sequences do not dominate, and report paired, bootstrapped differences instead of two separate scores. **Replication matters**: several test-only results here (GRU + pos over FFNN + pos, hybrid over its twin FFNN) disappeared on validation, and cross-validation reversed the first. A finding should hold on a second set of matches before it is called a finding. On the practical side, the project produced a reusable evaluation harness (identical-frame checks, paired match bootstrap, per-bucket CIs) and a workflow for offloading GPU training to Colab. I can bring both to the capstone as the team's evaluation and experiment-tracking owner.

---

## Appendix A — Reproduction

```
python -m src.download fetch --map inferno --subset all     # 289 demos, ~765 MB
python -m src.split                                          # fixed 70/10/20 match split
python -m src.features --map inferno                         # frames_inferno.parquet (~2 min)
python -m src.train --config configs/<run>.yaml              # constant, lgbm_*, mlp_*, gru*, lstm*, hybrid*
python -m src.evaluate --compare <run> <run> ...             # paired bootstrap, time/phase tables, figures
python -m src.report_figures                                 # report tables and Figures 2–5
python -m src.cv folds                                       # fixed CV folds; then `run --model <run>`, `compare`
pytest                                                       # 71 tests
```

- **Compute:** LightGBM and the E1 / E6 neural models ran on a MacBook CPU (4 threads). The hybrid, the twin FFNN and the LSTMs ran on a Colab T4 GPU via `scripts/colab_train.sh`, about 4× faster per epoch, about 2.6 compute units for those runs. The contact-features and cross-round runs also used a T4. In the cross-validation, the two GRUs ran on a T4 and the other four models on the CPU. GPU and CPU training agree to about 1e-4 but are not bit-identical; the hybrid and its twin FFNN were trained on the same device.
- **Seeds:** split seed 0; tuning seed 0; final seeds 0–4 (0–2 in cross-validation). Bootstrap seed 0, B = 2,000. Every run saves its config, seeds, package versions and git commit in `results/metrics/<run>/run_info.json`.
- **Decisions and findings logs:** `docs/decisions.md` (every choice and why), `docs/findings.md` (each step: expectation, result, consequence).

## References

- Xenopoulos, P. & Silva, C. (2022). *ESTA: An Esports Trajectory and Action Dataset.* arXiv:2209.09861.
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
- Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP. (GRU)
- Hochreiter, S. & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation. (LSTM)
- Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
