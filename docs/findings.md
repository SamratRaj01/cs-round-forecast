# Findings

How the project's answer has developed, one experiment at a time. Each step records what we expected, what we ran, what came out, and how that changed the next step. Steps are added as they happen and earlier steps are never rewritten afterwards, so the document shows how the thinking moved. Design details are in [`README.md`](../README.md), the reasons behind choices in [`decisions.md`](decisions.md), and the dated work log in [`progress.md`](progress.md).

**Question:** does remembering how a round has gone improve frame-by-frame predictions of who wins it, compared with a model that only sees the current moment?

**Setting:** professional CS:GO, Inferno only. 289 matches (ESTA dataset), split by match into 205 train / 27 validation / 57 test. Frames are sampled twice a second; every frame is labeled with its round's result. The test set holds 1,505 rounds and 286,624 scored frames. Every model is scored on exactly these frames.

**How the models are scored:**

- **Main metric:** log loss, averaged first within each round and then across rounds (round-weighted), so long rounds do not count more than short ones.
- **Predictions:** each model is trained with 5 seeds, and its predictions are averaged over the seeds before scoring.
- **Uncertainty:** 95% confidence intervals come from a bootstrap over test matches (2,000 resamples). Comparisons are paired: both models are scored on the same resampled matches.
- **Rule for H1, fixed before any training:** memory helps if the CI of (GRU − LightGBM) lies entirely below 0.

---

## Step 0: what the data said before any model (EDA, training split)

**Expectation:** history should matter most where the current frame is least informative.

**Observed** ([`notebooks/01_explore.ipynb`](../notebooks/01_explore.ipynb), [`results/figures/eda/`](../results/figures/eda/)):

- **Single features grow more informative as the round goes on.** In the first 20 s, single features separate CT wins from T wins only weakly. After about 100 s they separate them almost perfectly.
- **Early in the round, the signal is mostly economy.** In the first 20 s, equipment value has AUC 0.72, while players alive and HP sit at 0.53–0.55.
- **The plant splits rounds sharply.** CT win rate is 51.7%. CT wins 23% of planted rounds and 89% of unplanted ones.

**Consequence:** any gain from memory has to come early and mid-round, before the current frame becomes decisive. We fixed 20 s time buckets and live / post-plant phases as the breakdowns to look at, and put them in place before training.

## Step 1: baselines (Model 0 constant, Model 1 LightGBM snapshot)

**Expectation:** a snapshot model gets most of the way. It sets the bar that memory has to beat.

| Model | Round-weighted log loss [95% CI] | AUC | ECE |
|---|---|---|---|
| Constant (training CT rate) | 0.6937 [0.6906, 0.6969] | 0.500 | 0.017 |
| LightGBM snapshot | 0.4299 [0.4160, 0.4429] | 0.876 | 0.021 |

- LightGBM − constant: −0.264 [−0.278, −0.251]. The current frame carries a lot of information.
- LightGBM is well calibrated, and its error falls steadily through the round. The most useful features are CT equipment, T armor, T equipment and T players alive.

**Consequence:** the snapshot is strong. Memory must beat 0.4299.

## Step 2: a neural snapshot (MLP), as a same-family control

**Why we ran it:** a GRU differs from LightGBM in two ways at once, memory and model family. The MLP is the GRU with the recurrent layer swapped for feed-forward layers. It has the same inputs, training and tuning, but no memory.

**Expectation:** about as good as LightGBM.

**Observed:** MLP − LightGBM = **−0.0070 [−0.0122, −0.0019]**. The neural snapshot is *better* than LightGBM, mostly between 40 and 140 s.

**Consequence:** this changed how the headline has to be read. Any GRU gain over LightGBM would mix memory with model family. So **GRU vs. MLP** became the clean test of memory, and the pre-registered GRU-vs-LightGBM headline is reported alongside it.

## Step 3: the GRU (Model 3), learned memory

**Expectation (H1):** a GRU that reads the round so far beats the snapshot models, most clearly mid-round and after the plant (H2).

**Setup:** 18-config grid on validation (hidden 64/128/256 × 1/2 layers × dropout 0/0.2/0.4). Best: 256 units, 1 layer, dropout 0.2. Then 5 seeds. The hidden state starts fresh at every round.

| Model | Round-weighted log loss [95% CI] | Brier | AUC | ECE |
|---|---|---|---|---|
| LightGBM snapshot | 0.4299 [0.4160, 0.4429] | 0.144 | 0.876 | 0.021 |
| MLP snapshot | 0.4230 [0.4071, 0.4379] | 0.142 | 0.878 | 0.010 |
| **GRU** | **0.4231** [0.4078, 0.4374] | 0.142 | 0.877 | 0.015 |

| Paired difference (test) | Estimate [95% CI] | Reading |
|---|---|---|
| GRU − LightGBM (pre-registered headline) | **−0.0068 [−0.0119, −0.0017]** | CI below 0: H1 met as written |
| GRU − MLP (memory only) | **+0.0001 [−0.0015, +0.0019]** | no difference |

- **The GRU's whole gain over LightGBM is the same size as the MLP's.** It comes from the neural model family, not from memory.
- **Through the round:** GRU and MLP are within ±0.003 in every 20 s bucket up to 140 s, and equal in both phases (live 0.491 vs 0.492; post-plant 0.175 vs 0.175). H2's predicted mid-round and post-plant gap does not appear.
- **The one visible difference:** after 140 s the GRU scores 0.072, against 0.107 for the MLP. These are late post-plant frames from few rounds, and there is no CI for this bucket yet, so it is a lead, not a finding.
- **Per-frame log loss:** GRU − LightGBM is −0.0048 [−0.0100, +0.0003], so the gain is less certain when long rounds count more.

![Log loss through the round](../results/figures/compare_lgbm_snapshot_vs_lgbm_history_vs_gru_vs_mlp_snapshot/logloss_by_time_test.png)

**Consequence:** with these features, learned memory adds nothing measurable. The next question is whether *hand-made* memory does any better.

## Step 4: hand-made history (Model 2, LightGBM + history features)

**Why we ran it (H3):** if the GRU cannot find useful history, do explicit history features help? Possibly the GRU simply failed to learn them.

**Setup:** Model 1 plus 12 causal history features:
- change in team HP over the last 2 s and 5 s
- change in players alive over the last 5 s
- seconds since the last kill and since the last damage
- deaths per side in the last 10 s
- grenades thrown so far per side

Same grid and seeds as Model 1.

**Observed:**

- **History − snapshot (LightGBM): −0.0009 [−0.0031, +0.0011].** No measurable gain.
- **The features are barely used.** Together they account for 0.3% of the model's total gain.
- **They are not broken.** They all vary, their ranges are plausible, and each carries weak signal on its own (AUC 0.51–0.61). They are redundant once the current frame is known.
- GRU − LightGBM + history: −0.0059 [−0.0110, −0.0009], the same family gap as before.

**Consequence:** neither learned nor hand-made memory helps. The two methods agree, which makes "the GRU failed to learn" an unlikely explanation.

## Where we stand (after E1)

| Model | Sees | Round-weighted log loss |
|---|---|---|
| 0 Constant | nothing | 0.6937 |
| 1 LightGBM snapshot | current frame + round context | 0.4299 |
| 2 LightGBM + history | + hand-made history | 0.4290 |
| 1 MLP snapshot | current frame + round context | 0.4230 |
| 3 GRU | all frames so far + round context | 0.4231 |

**Interpretation:** the current frame's features, together with round context, act as a near-complete summary of the round. Examples are players alive, HP, armor, equipment, whether the bomb is planted, and the time. Fights change these numbers when they happen, so knowing *how* the round reached its current state adds almost nothing. This is the outcome the README called out as possible: "the current frame already holds most of the information."

**Limits of this conclusion:**

- **Inferno only.**
- **The frame features are team totals.** They don't say *where* players are, which is exactly the kind of information that moves continuously and might reward memory: rotations, fakes, a stacked or abandoned site.
- **Validation noise.** Validation loss moves about ±0.005 between epochs, so tuning picks partly on noise. The same protocol applies to every model.
- **Per-bucket paired CIs (H2) are not computed yet.**

## Next: Step 5, player positions (E6)

**Hypothesis, stated before running:** memory has nothing to remember because the current features don't move between fights. Positions move all the time. "The Ts were all on B ten seconds ago and are now in mid" is a fake-then-rotate story that a single frame can't show.

**What each outcome would mean:**

| Outcome | Reading |
|---|---|
| Positions help every model, and GRU + positions beats MLP + positions | Memory matters once the frame carries movement information |
| Positions help every model equally, and GRU ≈ MLP still | Where players are matters, but where they *were* does not |
| Positions help no model | The aggregates already capture what positions would add |

**Plan:**

- **Features:** per side, over alive players only:
  - nearest and average distance to sites A and B
  - players near each site
  - team spread
  - average speed
  - enemies currently spotted
- **Bomb:** the bomb's distance to each site.
- **Site centres:** taken from training-split plant positions, so no test information is used.
- **Models:** LightGBM, the MLP and the GRU, each trained with and without positions, on the same frames and with the same scoring.

## Step 5: results with player positions (E6)

**Setup:**
- 20 position features were added to the current-frame input of every model.
- LightGBM had its full 18-config grid.
- The MLP and the GRU reused their E1 architectures (MLP 128 × 1 × 0.4, GRU 256 × 1 × 0.2), with 5 seeds each and no new grid, to save about 4 h of CPU. This treats both neural models alike.
- The rebuilt feature table left every E1 feature bit-identical.

**Test results (round-weighted log loss, mean over 5 seeds):**

| Model | Without positions | With positions | Change [95% CI] |
|---|---|---|---|
| LightGBM | 0.4299 | 0.4262 | −0.0037 [−0.0073, −0.0001] |
| MLP snapshot | 0.4230 | 0.4188 | −0.0042 [−0.0083, −0.0001] |
| GRU | 0.4231 | **0.4170** | −0.0060 [−0.0100, −0.0023] |

| Paired difference (test) | Without positions (E1) | With positions (E6) |
|---|---|---|
| GRU − MLP (memory only) | +0.0001 [−0.0015, +0.0019] | **−0.0018 [−0.0032, −0.0005]** |
| GRU − LightGBM | −0.0068 [−0.0119, −0.0017] | −0.0092 [−0.0154, −0.0030] |

**What the test set shows:**

- **Positions help every model.** Each CI lies below 0, though two of them only just. Positions take 8% of LightGBM's gain; T spread is the most used. The history features took 0.3%.
- **With positions, memory helps a little on test for the first time.** The GRU gains more from positions than the MLP does, and GRU − MLP lies below 0.
- **The gap grows through the round, which is the shape H2 predicted:**

  | Seconds into round | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140+ |
  |---|---|---|---|---|---|---|---|---|
  | GRU + pos − MLP + pos | +0.001 | +0.000 | −0.000 | −0.001 | −0.003 | −0.008 | −0.010 | −0.033 |
  | Rounds in bucket | 1,505 | 1,504 | 1,453 | 1,310 | 1,089 | 742 | 326 | 100 |

  By phase: equal in live play (0.486 vs 0.486), GRU better after the plant (0.172 vs 0.176). A plausible mechanism: late in a round, *where players have been heading* separates a retake from a save. A single frame of positions can't show direction over several seconds.

**Why this is not yet a finding:**

- **Validation does not repeat it.** GRU + pos − MLP + pos on validation is −0.0002 [−0.0021, +0.0017]. The late-round pattern is absent there, and after the plant the GRU is slightly *worse* (0.169 vs 0.166). Validation is small (27 matches, 707 rounds) and was used for early stopping, but a real effect should still show some sign there.
- **The seeds overlap.** GRU seeds score 0.4181–0.4242, MLP seeds 0.4198–0.4241.
- **Per-frame log loss** gives −0.0012 [−0.0027, +0.0002], so the gap is less certain when long rounds count more.
- **The architectures were not retuned for the new inputs.** Some seeds of both models stopped improving after only 3–4 epochs, so a different setup could change the gap.
- **This was one of several comparisons made in E6.** H1 was pre-registered on E1 only, so E6 counts as exploratory.

**Reading so far:** positions are the first input where memory shows any sign of helping, and the sign sits where it should, late in the round and after the plant. The evidence is weak: it is small, it appears on test only, and it rests on untuned architectures. That makes it a hypothesis to confirm, not a result.

**What would confirm or reject it:**

1. Paired CIs per time bucket and phase on test (H2), so the late-round gap gets its own uncertainty.
2. The full 18-config grid for MLP + positions and GRU + positions. `decisions.md` names this as the step to take when the gap is close.
3. Optionally more seeds, to shrink the seed noise.

## Step 6: paired CIs per time bucket and phase (H2)

**Why we ran it:** Step 5's late-round GRU advantage had no uncertainty attached per bucket. H2 predicts the memory gap is largest mid-round and after the plant.

**Method:** the same paired match bootstrap (2,000 resamples), run separately inside each 20 s bucket and each phase. Round weights are recomputed within the group. The CIs are 95% per group and not adjusted for looking at 10 groups, so a single group just below 0 is weak evidence. Outputs are `paired_by_time_*.csv` and `paired_by_phase_*.csv` in each comparison folder, with plots in `results/figures/<comparison>/paired_by_time_*.png`.

**GRU − MLP (the memory test), groups whose CI excludes 0:**

| Comparison | Test | Validation |
|---|---|---|
| E1, no positions | 140 s+ only: −0.034 [−0.080, −0.004] (100 rounds) | none |
| E6, with positions | 100 s −0.008 [−0.012, −0.004]; 120 s −0.010 [−0.017, −0.004]; 140 s+ −0.033 [−0.065, −0.011]; post-plant −0.005 [−0.008, −0.001] | none; post-plant leans the other way, +0.003 [−0.000, +0.008] |

On test, E6 looks like H2 confirmed. Validation shows no trace of it.

**Cross-check: the memoryless LightGBM + positions as the reference (test):**

| Bucket | GRU + pos − LightGBM + pos | MLP + pos − LightGBM + pos |
|---|---|---|
| 100 s | −0.001 [−0.008, +0.006] | **+0.007 [+0.000, +0.014]** (worse) |
| 120 s | −0.008 [−0.017, +0.000] | +0.002 [−0.009, +0.012] |
| 140 s+ | +0.009 [−0.012, +0.035] | **+0.042 [+0.003, +0.097]** (worse) |
| post-plant | −0.001 [−0.007, +0.005] | +0.004 [−0.002, +0.010] |

**Reading:**

- **Late in the round, the GRU is level with LightGBM, which has no memory.** The MLP is the one that falls behind.
- **The E6 "memory gap" is mostly a weakness of the MLP, not a strength of memory.** Late frames are rare in training (100 test rounds reach 140 s), and the feed-forward network handles them badly. LightGBM and the GRU do not.
- **Mid-round, both neural models beat LightGBM equally,** for example at 20 s and 80 s and across all live play. That is the model-family gain again.
- **The headline comparison (GRU − LightGBM, E1)** is below 0 at 60, 80, 120 and 140 s+ and in live play. The MLP matches it mid-round, but not late.

**Conclusion after Step 6:**
- No comparison shows memory beating the best memoryless model in any part of the round.
- H2's predicted pattern (a larger gap late in the round and after the plant) appears only against the MLP, and only on test.
- The cleaner control for the late round is LightGBM, and against it the gap disappears.
- The full grid (Step 7, planned) can still change this if retuning moves the MLP or the GRU.
- Any hybrid model must be judged against the best memoryless model, LightGBM, as well as against its twin FFNN.

## Step 6b: sanity checks (overfitting and accuracy)

**Why we ran them:** to check that the log-loss story is not an artefact. Are the models overfitting? Does a plain accuracy view agree?

**Overfitting** (5-copy averages, round-weighted log loss; `results/metrics/overfitting_check.csv`). The neural copies were reloaded from their saved weights, and the LightGBM copies were retrained, which is deterministic. Every copy reproduced its saved validation predictions exactly.

| Model | Train | Validation | Test | Test − train |
|---|---|---|---|---|
| Constant | 0.6958 | 0.6934 | 0.6937 | −0.002 |
| LightGBM | 0.4066 | 0.4216 | 0.4299 | +0.023 |
| LightGBM + history | 0.4088 | 0.4217 | 0.4290 | +0.020 |
| LightGBM + positions | 0.3873 | 0.4157 | 0.4262 | +0.039 |
| MLP | 0.4324 | 0.4158 | 0.4230 | −0.009 |
| GRU | 0.4304 | 0.4146 | 0.4231 | −0.007 |
| MLP + positions | 0.4273 | 0.4105 | 0.4188 | −0.009 |
| GRU + positions | 0.4280 | 0.4103 | 0.4170 | −0.011 |

- **The neural models do not overfit.** Dropout and early stopping keep them from memorizing training rounds, so their training loss is no lower than their test loss. The limit is outcome noise, not capacity.
- **LightGBM overfits somewhat, more with positions** (+0.039). The fine-grained position values let it memorize training rounds. It still scores no worse on test than without positions.
- **Validation is optimistic by 0.007–0.011 for every trained model, and by 0 for the constant model.** Validation picks each config and stopping epoch, so part of its score is selection luck. Test is the honest number, and all comparisons use it.

**Accuracy** (P(CT) ≥ 0.5 counts as a CT call; round-weighted):

- **Overall:** every trained model scores 77.6–78.3%, against 50.6% for the constant model.
- **Comparisons:** none of the paired differences is significant. GRU − MLP is −0.22 points [−0.53, +0.07]. GRU + positions − LightGBM + positions is +0.56 [−0.41, +1.48].
- **Through the round** (`results/figures/accuracy_by_time_test.png`): about 64% in the first 10 s, 80% at 60 s, 92% at 100 s and about 97% after 140 s. All seven models stay within about 1–2 points of each other in every bucket.

**Reading:**
- Accuracy agrees with log loss: the models are nearly interchangeable, and time into the round dominates.
- Accuracy is too coarse to see the small log-loss gaps, which is why log loss was fixed as the headline metric before training.
- Late rounds are easy to call partly because they are close to decided, and only 100 test rounds last past 140 s.

## Step 7: the full grid for the neural models with positions (E6)

**Why we ran it:** Step 5 reused the E1 architectures to save CPU time, and `decisions.md` names a full retune as the step to take when GRU − MLP comes out close. Retuning could have moved either model. This step checks whether reusing the E1 architectures distorted anything.

**Setup:** the same 18-config grid as E1: hidden {64, 128, 256} × layers {1, 2} × dropout {0, 0.2, 0.4}. Each config was tuned on seed 0, then the best was retrained with 5 seeds. The optimizer, early stopping and features `[frame, context, position]` are unchanged. The runs are `mlp_position_grid` (9 min) and `gru_position_grid` (70 min), both run on 2026-12-03. Both exited cleanly with 18 tuned configs.

**What the grid chose:**

| Model | E1 architecture (Step 5) | Grid winner | Grid spread on validation (seed 0) |
|---|---|---|---|
| MLP + positions | 128 × 1 × 0.4 | 64 × 1 × 0.4 | 0.4130 – 0.4162 |
| GRU + positions | 256 × 1 × 0.2 | 128 × 1 × 0.4 | 0.4128 – 0.4157 |

- **The grid surface is flat.** All 18 configs fall within 0.003 of each other, which is less than the ±0.005 that validation loss moves between epochs, so the grid cannot really rank them.
- **Both winners are smaller and use more dropout.** With positions, 14 of 18 GRU configs and 15 of 18 MLP configs stopped improving after 4–9 epochs. In E1 most stopped after 13–22.
- **Repeated stopping epochs are expected.** Different configs often stop at exactly the same epoch (4, 9, 22) because every config is tuned on the same seed-0 batch order, so the validation minima line up. E1 shows the same pattern, and the five final seeds, which use different batch orders, stop at different epochs.

**Retuned vs E1 architecture (test, round-weighted log loss, paired):**

| Model | E1 architecture | Grid winner | Grid − E1 architecture |
|---|---|---|---|
| MLP + positions | 0.4188 | 0.4186 | −0.0002 [−0.0009, +0.0004] |
| GRU + positions | 0.4170 | 0.4167 | −0.0003 [−0.0017, +0.0011] |

Validation gives the same picture: +0.0001 for the MLP and −0.0004 for the GRU, and both CIs include 0. **Reusing the E1 architectures cost nothing.**

**The comparisons again, with the grid runs:**

| Paired difference | Test | Validation |
|---|---|---|
| GRU + pos − MLP + pos (memory only) | **−0.0019 [−0.0034, −0.0003]** | −0.0006 [−0.0032, +0.0021] |
| GRU + pos − LightGBM + pos | **−0.0095 [−0.0160, −0.0031]** | −0.0057 [−0.0138, +0.0022] |
| MLP + pos − LightGBM + pos | **−0.0077 [−0.0138, −0.0016]** | −0.0051 [−0.0130, +0.0026] |
| GRU + pos − LightGBM snapshot (E1) | **−0.0132 [−0.0198, −0.0067]** | **−0.0117 [−0.0194, −0.0029]** |

These are almost exactly the Step 5 numbers (GRU − MLP was −0.0018 on test and −0.0002 on validation).

**Per bucket (test), groups whose CI excludes 0:**

- **GRU + pos − MLP + pos:**
  - The GRU is better at 100 s (−0.009 [−0.015, −0.003]), 120 s (−0.011 [−0.020, −0.004]) and 140 s+ (−0.043 [−0.084, −0.015]).
  - It is slightly worse in the first 20 s (+0.002 [+0.000, +0.004]).
  - Post-plant is no longer significant: −0.004 [−0.008, +0.000].
  - On validation, no group excludes 0.
- **Against LightGBM + pos:**
  - The MLP is again significantly worse late: +0.007 at 100 s and +0.038 [+0.001, +0.093] at 140 s+.
  - The GRU is level at 140 s+ (−0.005 [−0.023, +0.015]).
  - The GRU is better at 80 s (−0.009 [−0.016, −0.002]) and 120 s (−0.012 [−0.022, −0.003]).
  - Both neural models beat it across live play (about −0.008).
- **Validation, against LightGBM + pos:** the GRU is better at 120 s (−0.010 [−0.017, −0.003]). No other group excludes 0, and at 140 s+ (40 rounds) both neural models trail by about +0.06 with wide CIs.

**Reading:**

- **Retuning changed nothing.** Every Step 5 and Step 6 conclusion stands, with numbers that moved by less than 0.0005.
- **The late-round GRU − MLP gap is still mostly an MLP weakness.** It appears on test only, the post-plant part of it has faded, and against LightGBM the GRU is only level at 140 s+.
- **One new detail:** at 120 s the GRU beats LightGBM + pos on both test and validation. It is the only group where memory beats the best memoryless model on both splits. It is a single group out of ten checked per split, with no correction for multiple comparisons, so it is a lead, not a finding.
- **The model-family gain is solid.** With positions, both neural models beat LightGBM + pos on test. The GRU with positions beats the E1 headline LightGBM on both splits.

**Conclusion after Step 7:**

- On Inferno, learned memory adds at most about 0.002 log loss over a feed-forward network given the same inputs, and only on test.
- Positions, and a neural model instead of trees, are what improve the predictions.
- **The bar for the hybrid model:** the GRU + pos grid run is the model to beat (0.4167 test, 0.4099 validation). A hybrid has to beat it and its own twin FFNN, and should be checked against LightGBM + pos late in the round, where the MLP was weak.

## Step 8: hybrid model (GRU over positions + feed-forward over the current frame)

*Naming (2026-12-16):* the hybrid's no-memory control is called the **twin FFNN** throughout: the same network with the GRU swapped for feed-forward layers. Its run names still start with `hybrid_twin`.

**Why we ran it:** Steps 5–7 left a small, test-only memory gain with positions. If memory helps through movement, a GRU that reads only the position features, next to a feed-forward branch that sees the whole current frame, should beat its twin FFNN and the plain GRU + pos.

**Expectation:** hybrid < twin FFNN, and hybrid ≤ GRU + pos (0.4167 test).

**Setup:** `configs/hybrid.yaml`, `configs/hybrid_twin.yaml`; same 18-config grid and 5 seeds as E1 / E6; both trained on a Colab T4 (decisions.md 2026-12-09). Grid winners: hybrid 64 × 2 × 0.4, twin FFNN 64 × 2 × 0.2; the 18 configs span 0.4126–0.4152 (hybrid) and 0.4122–0.4146 (twin FFNN) on validation.

**Result (round-weighted log loss, 5-seed means):**

| Model | Test | Validation |
|---|---|---|
| Hybrid | 0.4168 [0.4012, 0.4310] | 0.4102 |
| Twin FFNN (no memory) | 0.4184 | 0.4101 |
| GRU + pos (grid) | 0.4167 | 0.4099 |
| LightGBM + pos | 0.4262 | 0.4157 |

| Paired difference | Test | Validation |
|---|---|---|
| Hybrid − twin FFNN (memory of movement) | −0.0015 [−0.0031, +0.0000] | +0.0001 [−0.0020, +0.0021] |
| Hybrid − GRU + pos | +0.0001 [−0.0014, +0.0018] | +0.0003 [−0.0024, +0.0026] |
| Hybrid − LightGBM + pos | **−0.0094 [−0.0160, −0.0027]** | −0.0055 [−0.0138, +0.0023] |

**Per bucket (test):** the twin FFNN is worse than the hybrid at 100 s (+0.003 [+0.000, +0.006]) and post-plant (+0.003 [+0.000, +0.006]); on validation no group excludes 0. At 140 s+ the hybrid is **worse than GRU + pos** (GRU + pos − hybrid −0.036 [−0.072, −0.011], 100 rounds) and level with LightGBM + pos.

**Reading:**

- **Same picture as Steps 5–7.** Memory of movement buys about 0.0015 on test, with a CI touching 0, and nothing on validation.
- **Splitting the network does not help.** The hybrid ties the plain GRU + pos overall, and late in long rounds it is worse: its feed-forward branch seems to bring back the MLP's late-round weakness.
- Both neural models still beat LightGBM + pos on test, not on validation.

**Conclusion after Step 8:** a hybrid architecture adds nothing over GRU + pos. The evidence that memory helps on Inferno stays at "≤ 0.002, test only".

### Step 8b: grid-edge check (hidden 16 / 32)

Both hybrid winners sat at hidden 64, the grid's smallest, so `hybrid_small` and `hybrid_twin_small` searched hidden 16 / 32 (12 configs, then 5 seeds; T4). Both picked 32 × 2 × 0.2.

| Run | Test | Validation |
|---|---|---|
| Hybrid (main grid) | 0.4168 | 0.4102 |
| Hybrid, hidden 16 / 32 | 0.4186 | 0.4100 |
| Twin FFNN (main grid) | 0.4184 | 0.4101 |
| Twin FFNN, hidden 16 / 32 | 0.4179 | 0.4103 |

- On validation, where models are selected, the smaller networks are level (all within 0.0003).
- On test the small hybrid is worse than the main one (−0.0018 [−0.0034, −0.0002] for main − small), and small hybrid − small twin FFNN is +0.0007 [−0.0005, +0.0018].
- **Reading:** the grid is flat below 64 as well. Test differences of ~0.002 come and go between equally good validation picks, which is the size of the hybrid − twin FFNN "gain" in Step 8. The main runs stand.

## Step 9: E3, GRU vs. LSTM

**Why we ran it:** to check whether the cell type matters, and whether the small GRU-over-MLP edge with positions (Steps 5–7) is about memory in general or about this GRU run.

**Setup:** `lstm` (frame + context, vs. the E1 GRU) and `lstm_position_grid` (+ positions, vs. `gru_position_grid`); same 18-config grid and 5 seeds; Colab T4 (the GRUs ran on CPU). Winners: 256 × 1 × 0.4 (E1 GRU: 256 × 1 × 0.2) and 64 × 1 × 0.2 (GRU + pos: 128 × 1 × 0.4).

| Model | Test | Validation |
|---|---|---|
| LSTM | 0.4231 | 0.4160 |
| GRU (E1) | 0.4231 | 0.4146 |
| MLP snapshot | 0.4230 | 0.4158 |
| LSTM + pos | 0.4184 | 0.4105 |
| GRU + pos | 0.4167 | 0.4099 |
| MLP + pos | 0.4186 | 0.4106 |

| Paired difference | Test | Validation |
|---|---|---|
| GRU − LSTM | −0.0000 [−0.0013, +0.0013] | −0.0014 [−0.0036, +0.0009] |
| MLP snapshot − LSTM | −0.0001 [−0.0018, +0.0015] | −0.0003 [−0.0028, +0.0026] |
| GRU + pos − LSTM + pos | −0.0017 [−0.0033, −0.0001] | −0.0006 [−0.0030, +0.0022] |
| MLP + pos − LSTM + pos | +0.0002 [−0.0015, +0.0020] | +0.0000 [−0.0027, +0.0025] |
| LightGBM + pos − LSTM + pos | **+0.0079 [+0.0013, +0.0143]** | +0.0051 [−0.0035, +0.0141] |

**Reading:**

- **Without positions, the cell type does not matter:** LSTM = GRU = MLP on test to four decimals.
- **With positions, the LSTM matches the MLP, not the GRU.** A second recurrent model with the same memory budget shows none of the GRU + pos test edge. The GRU + pos − MLP + pos gap (−0.0019 on test, nothing on validation) therefore looks specific to that GRU run, not a property of memory.
- The neural models' edge over LightGBM holds for the LSTM too.

**Conclusion after Step 9:** on Inferno, with round context and the current frame as input, memory (GRU, LSTM, or a GRU over positions) adds nothing that replicates. The gains come from positions and from the neural model family.

## Step 10: contact features for the hybrid

**Why we ran it:** the hybrid only tied GRU + pos (Step 8). This checks whether it was short of information: the position features describe each team separately, not the teams relative to each other.

**Expectation (rule fixed before training, decisions.md 2026-12-16):** contact helps if the test CI of (hybrid + contact − hybrid) lies entirely below 0, and is solid only if validation also improves. A small gain or none was expected.

**Setup:** 9 current-frame features: distances between the teams, players near or facing an enemy, and each side's distance to the bomb. `hybrid_contact` and `hybrid_twin_contact`, same 18-config grid and 5 seeds, Colab T4. Winners: hybrid 256 × 2 × 0.0, twin FFNN 64 × 2 × 0.2.

| Model | Test | Validation |
|---|---|---|
| Hybrid + contact | 0.4171 | 0.4082 |
| Twin FFNN + contact (no memory) | **0.4162** | 0.4083 |
| Hybrid | 0.4168 | 0.4102 |
| Twin FFNN (no memory) | 0.4184 | 0.4101 |
| GRU + pos (grid) | 0.4167 | 0.4099 |
| LightGBM + pos | 0.4262 | 0.4157 |

| Paired difference | Test | Validation |
|---|---|---|
| **Hybrid + contact − hybrid (the fixed rule)** | +0.0003 [−0.0014, +0.0020] | −0.0020 [−0.0044, +0.0004] |
| Twin FFNN + contact − twin FFNN | **−0.0022 [−0.0037, −0.0006]** | **−0.0019 [−0.0038, −0.0002]** |
| Hybrid + contact − twin FFNN + contact (memory) | +0.0009 [−0.0004, +0.0023] | −0.0000 [−0.0018, +0.0018] |
| Twin FFNN + contact − GRU + pos | −0.0005 [−0.0022, +0.0010] | −0.0017 [−0.0048, +0.0010] |

**Where the twin FFNN gains (test):** mostly after the plant, −0.0059 [−0.0097, −0.0024]; validation points the same way but includes 0 (−0.0017 [−0.0060, +0.0027]).

**Reading:**

- **The fixed rule is not met.** Contact features do not improve the hybrid on test. Its validation gain does not carry over.
- **They do help the model without memory,** by about 0.002 on both test and validation. This was a secondary comparison and the gain is small, about the size of the differences that came and went in Step 8b, so it is suggestive rather than settled.
- **The memory gap disappears.** The earlier hybrid edge over its twin FFNN (−0.0015 on test) is now +0.0009, in the twin FFNN's favour, with a CI that includes 0. One possible explanation is that the GRU was partly making up for information missing from the current frame; this experiment does not prove it.
- The twin FFNN + contact has the lowest test loss of any model so far, but it is not measurably better than GRU + pos or the hybrid.

**Conclusion after Step 10:** richer information about the current moment helps a little at most, and memory still adds nothing that replicates.

## Step 11: 5-fold cross-validation of the six key models

**Why we ran it:** validation has only 27 matches, and the GRU + pos vs. MLP + pos gap appeared on test but not on validation. CV scores all 232 train + validation matches while held out.

**Setup (fixed before training, decisions.md 2026-12-16):** 5 folds by match, the same for every model; test matches excluded; frozen hyperparameters; early stopping on ~10% of the training-fold matches; 3 seeds averaged. GRUs on a Colab T4, the rest on the Mac CPU. 6,142 held-out rounds.

| Model | CV round-weighted log loss | Accuracy | Test (for reference) |
|---|---|---|---|
| LightGBM | 0.4520 [0.4449, 0.4591] | 76.0% | 0.4299 |
| MLP | 0.4445 [0.4373, 0.4515] | 76.6% | 0.4230 |
| GRU | 0.4455 [0.4384, 0.4528] | 76.5% | 0.4231 |
| LightGBM + pos | 0.4474 [0.4406, 0.4544] | 76.2% | 0.4262 |
| **MLP + pos** | **0.4393 [0.4324, 0.4463]** | 76.7% | 0.4186 |
| GRU + pos | 0.4407 [0.4335, 0.4478] | 76.6% | 0.4167 |

| Question | Paired difference | CV | Folds below 0 |
|---|---|---|---|
| Memory | GRU − MLP | +0.0011 [−0.0001, +0.0022] | 1 of 5 |
| Memory | **GRU + pos − MLP + pos** | **+0.0014 [+0.0005, +0.0023]** | 1 of 5 |
| Model family | MLP − LightGBM | **−0.0075 [−0.0102, −0.0047]** | 5 of 5 |
| Model family | GRU − LightGBM | **−0.0064 [−0.0094, −0.0035]** | 5 of 5 |
| Model family | MLP + pos − LightGBM + pos | **−0.0081 [−0.0109, −0.0052]** | 5 of 5 |
| Model family | GRU + pos − LightGBM + pos | **−0.0068 [−0.0097, −0.0038]** | 5 of 5 |
| Positions | LightGBM | **−0.0045 [−0.0060, −0.0031]** | 5 of 5 |
| Positions | MLP | **−0.0052 [−0.0068, −0.0035]** | 5 of 5 |
| Positions | GRU | **−0.0049 [−0.0068, −0.0030]** | 5 of 5 |

**Reading:**

- **Memory does not help.** The test-only edge of GRU + pos (−0.0019) reverses: in CV the GRU is slightly worse. The size is tiny, and the bootstrap ignores that the folds share training data, so the safe claim is "no benefit", not "memory hurts".
- **Neural models beat LightGBM and positions help every model,** in all five folds.
- **CV scores are about 0.02 worse than test for every model.** The gap is the same size for all six, which fits slightly easier test matches (Step 6b found the neural models scoring worse on their own training matches than on test). Each CV model also trains on somewhat fewer matches. Compare models within a column, not across columns.

**Conclusion after Step 11:** the three main claims (model family helps, positions help, memory does not) hold on 232 further matches. MLP + pos is the model to prefer: best in CV, level with GRU + pos on test, simpler and cheaper.

### Step 11b: the late-round exception (exploratory)

GRU + pos − MLP + pos by seconds into the round. Looked at after Step 11, with no rule fixed beforehand:

| Seconds | CV | Test |
|---|---|---|
| 0–80 | +0.0015 to +0.0032 per bucket, all CIs above 0 | −0.0007 to +0.0019 |
| 80–100 | −0.0001 [−0.0024, +0.0021] | −0.0027 [−0.0065, +0.0008] |
| 100–120 | −0.0013 [−0.0042, +0.0014] | **−0.0093 [−0.0149, −0.0034]** |
| 120–140 | **−0.0082 [−0.0138, −0.0029]** | **−0.0113 [−0.0196, −0.0037]** |
| 140+ | **−0.0141 [−0.0256, −0.0034]** | **−0.0429 [−0.0841, −0.0145]** |

- **After 120 s the GRU beats the MLP on both CV and test.** At 120–140 s it also beats LightGBM + pos on both (CV −0.0077 [−0.0143, −0.0010], test −0.0120 [−0.0215, −0.0026]), so that bucket is not only an MLP weakness, as Steps 6 and 9 read it. At 140 s+ it is level with LightGBM + pos.
- Only about 21% of rounds last past 120 s (1,276 of 6,142 in CV), and the GRU is slightly worse before 80 s, so overall it does not win.
- The two models differ in size as well (GRU 128 hidden, 77,825 parameters; MLP 64 hidden, 7,425), so this is not clean proof that memory is the cause.

## Step 12: carrying the GRU's memory across rounds (exploratory)

**Why we ran it:** resetting the hidden state every round could be holding the GRU back. `gru_match` carries it through the whole match; inputs, grid, seeds and early stopping are those of `gru_position_grid` (decisions.md 2026-12-16). Colab T4. Winner: 256 × 1 × 0.0; the settings checked lie close together, as in every grid so far.

**Rule fixed before training:** it helps if the CV CI of (`gru_match` − `gru_position_grid`) lies entirely below 0.

| Model | CV | Test | Validation |
|---|---|---|---|
| GRU + pos, memory across the match | 0.4400 | 0.4177 | 0.4108 |
| GRU + pos, reset every round | 0.4407 | 0.4167 | 0.4099 |
| MLP + pos (no memory) | 0.4393 | 0.4186 | 0.4106 |

| Paired difference | CV | Test |
|---|---|---|
| **Across the match − reset every round** | −0.0007 [−0.0018, +0.0005], 3 of 5 folds | +0.0010 [−0.0004, +0.0024] |
| Across the match − MLP + pos | +0.0007 [−0.0004, +0.0018] | −0.0009 (no CI computed) |

**Reading:**

- **The rule is not met.** The difference is small and changes sign between CV and test.
- If earlier rounds held useful information, the gain should grow as the match goes on. It does not: rounds 2–5, 6–15, 16–30 and 31+ all include 0, in CV and on test. The late-round CV gain at 140 s+ (−0.0062 [−0.0116, −0.0013]) does not appear on test (+0.0015).
- **Limits:** there are only 205 training matches, so a weak pattern (team habits, form) could be there and not be learned. Hand-made summaries of earlier rounds were not tried.

**Conclusion after Step 12:** with score and economy already given as inputs, carrying memory across rounds makes no measurable difference. The per-round reset did not hold the GRU back.
