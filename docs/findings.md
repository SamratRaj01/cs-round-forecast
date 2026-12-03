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
