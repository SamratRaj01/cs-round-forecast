# CS Round Forecast

**Frame-by-frame round win probability in professional Counter-Strike, using a GRU.**

A recurrent model watches a Counter-Strike round as it unfolds, two frames per second, and after every frame estimates the probability that the Counter-Terrorists (CT) win that round. The central question is whether remembering how the round got here improves on a model that only sees the current moment.

---

## Contents

1. [Problem](#1-problem)
2. [Research question](#2-research-question)
3. [Dataset](#3-dataset)
4. [Problem formulation](#4-problem-formulation)
5. [Features](#5-features)
6. [Labels: how frames learn without their own label](#6-labels-how-frames-learn-without-their-own-label)
7. [Pipeline](#7-pipeline)
8. [Models](#8-models)
9. [Training setup](#9-training-setup)
10. [Evaluation](#10-evaluation)
11. [Experiments](#11-experiments)
12. [Worked example](#12-worked-example)
13. [Risks and pitfalls](#13-risks-and-pitfalls)
14. [Repository structure](#14-repository-structure)
15. [Suggested schedule](#15-suggested-schedule)
16. [References](#16-references)

---

## 1. Problem

Counter-Strike: Global Offensive (CS:GO) is played in rounds. Two teams of five, the Counter-Terrorists (CT) and the Terrorists (T), fight until one side meets a win condition:

| Side | Wins the round by |
|---|---|
| CT | eliminating all T players, defusing the bomb, or running out the clock without a plant |
| T | eliminating all CT players, or the planted bomb exploding |

A round lasts about 94 seconds on average and passes through four phases:

| Phase | Length | What happens |
|---|---|---|
| Freeze time | 20 s | Players buy equipment and cannot move. **ESTA has no frames here, so it is not modeled.** |
| Live play | up to 1:55 | The main part of the round |
| Bomb planted | 40 s | Replaces the rest of the round clock |
| Round end | 5 s | Outcome already decided |

**Goal:** at every moment of a round, estimate the probability that CT wins that round.

**Scope:** the target is the **round**, not the whole map or match. Predicting the map winner would be a separate model built on top of this one.

---

## 2. Research question

> How much does remembering the history of a round improve win-probability estimates, compared with a model that only sees the current game state?

The current frame already summarizes much of the history: if CT is down to 2 players, fights were lost. Snapshot models score well for this reason. Our frame features are compressed team totals, though, and some information is lost. History may recover it:

- **Trends:** HP or players dropping fast vs. staying stable, which shows whether a fight is happening and who is winning it
- **Time since the last kill or damage:** a long quiet stretch means something different from fresh contact
- **Movement over time:** where players are heading, e.g. CT walking away from a planted bomb (a save) vs. toward it (a retake)
- **Pace:** a fast rush vs. a slow round

The project measures how much these matter, and in which situations.

### Hypotheses

- **H1:** a GRU over the full frame sequence achieves lower log loss than a snapshot model on the same test frames.
- **H2:** the gap is largest mid-round and after a bomb plant, and smallest in the first seconds of live play.
- **H3:** part of the gain can be captured with simple hand-made history features. The GRU's added value over those features shows what learned memory finds beyond them.

Any outcome is a valid result, including "the current frame already holds most of the information."

---

## 3. Dataset

**ESTA: Esports Trajectories and Actions** (Xenopoulos & Silva, 2022)

| | |
|---|---|
| Source | Professional CS:GO tournaments, January 2021 – May 2022, in two subsets: **LAN** (680 demos, July 2021 – May 2022) and **Online** (878 demos, January 2021 – May 2022). We use both and record each demo's subset. |
| Size | 1,558 parsed map demos, 7.9m game frames, 8.6m player actions, 417k player trajectories |
| Format | One compressed JSON per map demo |
| Sampling | 2 frames per second (servers run at 64–128 ticks per second) |
| Rounds | About 42,000 in total (our estimate: 7.9m frames ÷ ~188 frames per round) |
| License | CC BY-SA 4.0 |
| Data | https://github.com/pnxenopoulos/esta |
| Parser | `awpy` (the library that produced ESTA) |

### Structure of one file

```
map demo (one JSON file)
├── match and demo metadata (map name, tick rate, ...)
├── parserParameters
├── serverVars (round length, bomb timer, ...)
└── gameRounds: list
    └── round
        ├── metadata (round number, starting equipment values, end reason, winner)
        ├── events (damages, kills, flashes, grenades, weapon fires, bomb events)
        └── frames: list, 2 per second
            └── frame
                ├── global: tick, clock, bomb status, active smokes and fires
                ├── ct team: players + team aggregates
                └── t team:  players + team aggregates
                    └── player: 40+ attributes (position, velocity, view direction,
                                HP, armor, inventory, flags, ping, ...)
```

Field names above are descriptive. The confirmed keys and their caveats are in [`docs/schema.md`](docs/schema.md).

### Demos per map

| | Inferno | Mirage | Nuke | Dust 2 | Overpass | Vertigo | Ancient | Train |
|---|---|---|---|---|---|---|---|---|
| LAN | 124 | 130 | 116 | 75 | 75 | 77 | 83 | 0 |
| Online | 165 | 148 | 144 | 122 | 106 | 92 | 49 | 52 |
| **Total** | **289** | 278 | 260 | 197 | 181 | 169 | 132 | 52 |

Map layout changes how rounds play out, so the published benchmark trains one model per map. **We start with Inferno** (289 demos: 124 LAN + 165 Online, roughly 7,800 rounds and 1.5m frames). Train is excluded because it has too few demos.

### Round outcomes

| CT eliminates T | Bomb defused | Time runs out | Bomb explodes | T eliminates CT |
|---|---|---|---|---|
| 37% | 12% | 5% | 19% | 27% |

CT wins about 54% of rounds overall, so the classes are close to balanced. About 30% of rounds include a bomb plant.

---

## 4. Problem formulation

### Unit of data

**One round = one sequence.** A map demo contributes about 27 rounds.

### Input space

Each frame becomes a feature vector:

```
x_t ∈ R^d        d ≈ 30 (see Section 5)
```

A round is the sequence of its frames:

```
X = (x_1, x_2, ..., x_T)        T varies: ~100 frames for a quick round, 250+ after a plant
```

### Output space

One probability per frame:

```
p_t = P(CT wins this round | x_1, ..., x_t)        p_t ∈ [0, 1]
```

The output is a sequence the same length as the input. Each `p_t` uses only frames up to `t`, never the future. T's probability is `1 − p_t`.

### Target

One value per round, copied to every frame of that round:

```
y = 1 if CT won the round, 0 if T won
```

### Loss

Binary cross-entropy, averaged over all real (unpadded) frames:

```
L = −(1/N) Σ_rounds Σ_t [ y · ln(p_t) + (1 − y) · ln(1 − p_t) ]
```

### Hidden state

The GRU's hidden state is **reset at the start of every round** (`h_0 = 0`, or computed from round-level context; see Section 5). The game itself resets each round (positions, health, clock), and rounds are shuffled across batches during training, so no hidden state is carried between rounds. Information that does carry over between rounds (score, economy, side) enters as explicit features.

---

## 5. Features

### Per-frame features (change during the round)

| Group | Feature | Range |
|---|---|---|
| Time | seconds since freeze end | 0 – ~157 |
| Time | clock left (round clock before a plant, bomb clock after) | 0 – 115 |
| Phase | bomb planted (no freeze-time frames exist) | {0, 1} |
| Bomb | planted at site A / site B | 2 × {0, 1} |
| Bomb | bomb carrier alive (T) | {0, 1} |
| Map effects | active smokes | 0 – ~10 |
| Map effects | active fires | 0 – ~10 |
| Per team (×2) | players alive | 0 – 5 |
| Per team (×2) | total HP | 0 – 500 |
| Per team (×2) | total armor | 0 – 500 |
| Per team (×2) | helmets | 0 – 5 |
| Per team (×2) | current equipment value | $0 – ~30k |
| Per team (×2) | grenades remaining | 0 – ~20 |
| T only | bomb carrier in a bomb zone (`isInBombZone` is only set for the carrier) | {0, 1} |
| CT only | defuse kits | 0 – 5 |

### Round-level context (constant within a round)

| Feature | Why it matters |
|---|---|
| Round number | Pistol rounds (1 and 16) and late rounds play very differently |
| Score (CT, T) | Teams near the end of a half or map change their risk-taking |
| Half (first / second / overtime) | Which side each team is on, and that sides have switched |
| Start-of-round equipment value (CT, T) | The economy: full buy vs. eco round |

These are either copied onto every frame or used to compute the initial hidden state through a small linear layer: `h_0 = tanh(W · c + b)`. We try both.

### Hand-made history features (Model 2 only)

| Feature | Window |
|---|---|
| Change in team HP (CT, T) | last 2 s and last 5 s |
| Change in players alive (CT, T) | last 5 s |
| Seconds since the last kill | – |
| Seconds since the last damage event | – |
| Kills by each side | last 10 s |
| Grenades thrown so far by each side | round so far |

These let a snapshot model see some history explicitly, which separates "history helps" from "learned memory helps."

### Optional extensions

- **Player positions:** per-player location and velocity, aggregated per team (mean distance to each bomb site, spread) or fed through a small set encoder. Needed to capture rotations and saves.
- **Event counts between frames:** damage, kills, flashes and grenades in each 0.5 s window.

### Preprocessing

- Scale numeric features using **training-set statistics only**.
- Pad rounds to the batch's longest length and use a mask (or `pack_padded_sequence`) so padding never affects the hidden state or the loss.

---

## 6. Labels: how frames learn without their own label

No frame has its own label. Nobody records the "true" win probability at second 45 of a round. Every frame is instead labeled with **its round's final result**.

This works because cross-entropy loss is minimized by the true frequency of the outcome. Suppose the training data contains 1,000 frames in the situation "post-plant, CT 2 vs T 4, 20 seconds on the bomb," and CT went on to win 300 of those rounds:

| Model predicts | Loss on 300 CT wins | Loss on 700 CT losses | Total |
|---|---|---|---|
| 0.10 | 691 | 74 | 765 |
| 0.20 | 483 | 156 | 639 |
| **0.30** | **361** | **250** | **611 (lowest)** |
| 0.50 | 208 | 485 | 693 |

The loss is lowest at exactly the real win rate for that situation. Training on "what eventually happened" therefore teaches the model "how often this kind of situation leads to a CT win."

Early in a round, similar-looking states lead to both outcomes, so the model learns to output about 0.5. As the round develops, outcomes for similar situations become more one-sided and predictions move toward 0 or 1.

This is the standard approach for sports win-probability models, and the one the ESTA paper uses.

---

## 7. Pipeline

```
ESTA JSON → rounds → frame features → sequences + labels → split → normalize → train → evaluate
```

1. **Load:** read the compressed JSON files for one map and extract each file's list of rounds.
2. **Clean:** drop broken or restarted rounds and rounds with missing or very few frames.
3. **Build features:** turn each frame into the per-frame vector and attach the round-level context.
4. **Make sequences:** one round becomes one sequence labeled `y ∈ {0, 1}`. Store the round length for masking.
5. **Split by match:** 70% train / 10% validation / 20% test, assigned **by match**, never by round. Rounds from the same game share teams and economy, and a round-level split leaks information.
6. **Normalize:** fit scalers on the training set and apply them everywhere.
7. **Train:** baselines and GRU on identical splits.
8. **Evaluate:** score every model on exactly the same test frames (Section 10).

---

## 8. Models

| # | Model | Sees | Purpose |
|---|---|---|---|
| 0 | **Constant** | nothing | Always predicts the training CT win rate (~0.54). Floor every model must beat. |
| 1 | **Snapshot** | current frame | LightGBM (and an MLP) on one frame. Strong baseline. |
| 2 | **Snapshot + history features** | current frame + hand-made history | Same as Model 1 with the history features from Section 5. |
| 3 | **GRU** | all frames so far | The main model: learned memory over the round. |
| 3b | **LSTM** (optional) | all frames so far | Same architecture with LSTM cells, for comparison. |

### Why a GRU

- **Streams naturally:** a new frame arrives every 0.5 s and the GRU updates with one cheap step, without reprocessing the round.
- **Handles any length:** rounds run from about 100 to 250+ frames.
- **Causal by construction:** the prediction at frame `t` can only use frames 1…t, so the future cannot leak in.
- **Fits the data size:** one map gives about 7,800 rounds. A small GRU (1–2 layers, 64–128 units) can learn from that without heavy overfitting. A transformer would likely need more data or careful regularization.
- **GRU vs. LSTM:** similar accuracy on sequences of a few hundred steps, but with 2 gates instead of 3, so roughly 25% fewer parameters and faster training.

### Why the alternatives aren't the main model

| Model | Limitation for this problem |
|---|---|
| MLP / LightGBM on one frame | No memory of how the round got here. Strong, so used as the baseline. |
| 1D CNN / TCN | Sees only a fixed window of recent frames unless made deep or dilated. |
| Transformer | Data-hungry for ~7,800 rounds; needs caching to stream efficiently. |

### GRU architecture

```
x_t (≈30) → Linear(30 → 64) + ReLU → GRU(64 → 128, 2 layers, dropout 0.2) → Linear(128 → 1) → sigmoid → p_t
h_0 = 0   or   h_0 = tanh(W · round_context + b)
```

---

## 9. Training setup

| Setting | Value (starting point) |
|---|---|
| Batch | 64 rounds, padded and masked |
| Optimizer | Adam, learning rate 1e-3 |
| Loss | masked binary cross-entropy over all real frames |
| Gradient clipping | max norm 1.0 |
| Early stopping | on validation log loss, patience 10 epochs |
| Seeds | 5 per model |
| Frames used in loss | all except the round-end phase |

Tune hidden size (64 / 128 / 256), layers (1 / 2) and dropout (0 / 0.2 / 0.4) on the validation set. Tune LightGBM's learning rate, number of leaves and minimum child samples on the same validation set.

---

## 10. Evaluation

Every model is scored on **exactly the same test frames**. Each prediction `p_t` is compared with its round's result `y`.

### Metrics

| Metric | What it tells you |
|---|---|
| **Log loss** (primary) | Quality of the probabilities; punishes confident wrong answers hard |
| **Brier score** | Mean squared error of the probability; easier to interpret |
| **Expected calibration error (ECE)** | Whether "70% CT" really means CT wins ~70% of the time; 10 equal-width bins |
| **Reliability diagram** | The calibration picture behind ECE |
| **Accuracy / AUC** | Secondary; whether the model favors the right side |

### Rules

- **Exclude the round-end phase.** The outcome is already decided, so those frames are trivially easy and inflate scores.
- **Weight rounds equally.** Long rounds have more frames. Report metrics averaged within each round first and then across rounds, alongside the plain per-frame average.

### Breakdowns

- **By time into the round:** 0–20 s, 20–40 s, … Expect near-chance accuracy at the start and steady improvement. A plot of log loss vs. time into the round, one line per model, is the key figure.
- **By phase:** live play before a plant, after the plant. (ESTA has no freeze-time frames.)
- **By round type:** pistol, eco, full buy (from start-of-round equipment value).

### Uncertainty

- Mean and standard deviation over 5 seeds.
- 95% confidence intervals from a bootstrap that resamples **test matches**, not frames.

### Qualitative analysis

- Plot `p_t` over several test rounds for every model, including an upset and a save (CT gives up the round to keep weapons).
- Check that predictions move with game events: a kill, a bomb plant, a lost fight.

### Comparison with the ESTA paper

The paper scored one randomly chosen frame per round, with a random rather than match-based split. For a rough comparison, also report log loss on one random test frame per round. The main comparison is between our own models on our own split.

---

## 11. Experiments

| ID | Experiment | Question it answers |
|---|---|---|
| E1 | Models 0, 1, 2, 3 on Inferno | Does history help, and does learned memory beat hand-made history? |
| E2 | Log loss by time into round and by phase | Where in the round does history help most? (H2) |
| E3 | GRU vs. LSTM | Does the cell type matter? |
| E4 | Round context as features vs. as `h_0` | Which way of giving round context works better? |
| E5 | GRU without round context | How much do score and economy contribute? |
| E6 | Add player-position features to Models 1–3 | Does movement information change the picture? |
| E7 | Repeat E1 on Mirage (and optionally Nuke) | Do the findings hold on another map? |
| E8 (stretch) | Train on all maps with a map embedding | Can one model serve every map? |

### Reading the E1 results

| Outcome | Interpretation |
|---|---|
| GRU < Model 2 < Model 1 (log loss) | History matters, and learned memory captures it best |
| GRU ≈ Model 2 < Model 1 | History matters, but simple features capture most of it |
| All ≈ Model 1 | The current frame already holds most of the information |

---

## 12. Worked example

Partway through a round, CT is down 2v4 after an early fight. The model outputs **p_t = 0.30**. CT then wins a clutch, so **y = 1**.

**Was the model wrong?** Not necessarily. 0.30 means "CT wins about 3 in 10 rounds that look like this." This round is one of the 3. A single outcome can't show whether 0.30 was a good estimate.

**Score at that frame:**

| Prediction | Log loss (y = 1) | Brier (y = 1) |
|---|---|---|
| 0.05 | 3.00 | 0.90 |
| **0.30** | **1.20** | **0.49** |
| 0.50 | 0.69 | 0.25 |
| 0.70 | 0.36 | 0.09 |

The penalty is moderate because the model wasn't overconfident.

**What decides whether the model is good:**

- **Calibration:** across all test frames where the model said about 0.30, CT should win about 30% of those rounds.
- **Trajectory:** as CT starts winning fights, `p_t` should climb (0.30 → 0.55 → 0.85) before the round ends.
- **Timing:** a 0.30 early in the round is reasonable; a 0.30 two seconds before CT wins is a real miss.

**In training**, this frame pushes predictions for similar states up, while rounds CT lost from similar states push them down. Over thousands of rounds the pressures balance at the true win rate.

---

## 13. Risks and pitfalls

| Risk | Mitigation |
|---|---|
| Leakage between train and test | Split by match, never by round |
| Round-end frames inflate scores | Exclude the round-end phase from loss and metrics |
| Long rounds dominate the metrics | Report round-weighted metrics |
| Coarse 2 Hz sampling misses fast exchanges | Add event counts between frames (optional) |
| Stray rounds from server plugins (restarts after disconnects) | Drop rounds with inconsistent scores or very few frames |
| Saves are labeled as CT losses even when CT wins fights | Treat as a case study; position features help |
| Data is CS:GO from 2021–2022, not Counter-Strike 2 | State results apply to that era of play |
| Overfitting with ~7,800 rounds | Small model, dropout, early stopping, multiple seeds |
| Tooling: ESTA was produced with an older `awpy` release for CS:GO | Read the JSON files directly; check the ESTA repository for the file format before installing parsers |

---

## 14. Repository structure

```
cs-round-forecast/
├── README.md
├── requirements.txt
├── configs/
│   ├── baseline.yaml
│   └── gru.yaml
├── data/
│   ├── raw/            # ESTA files (not committed)
│   └── processed/      # cached feature tensors and splits
├── src/
│   ├── load.py         # read JSON, extract rounds
│   ├── clean.py        # drop broken rounds
│   ├── features.py     # per-frame, round-context and history features
│   ├── split.py        # match-level train/val/test split
│   ├── dataset.py      # PyTorch Dataset, padding, masks
│   ├── models/
│   │   ├── baselines.py   # constant, LightGBM, MLP
│   │   └── recurrent.py   # GRU and LSTM
│   ├── train.py
│   └── evaluate.py     # metrics, breakdowns, bootstrap, plots
├── notebooks/
│   ├── 01_explore.ipynb
│   ├── 02_baselines.ipynb
│   ├── 03_gru.ipynb
│   └── 04_analysis.ipynb
└── results/
    ├── metrics/
    └── figures/
```

### Requirements

```
numpy
pandas
scikit-learn
lightgbm
torch
matplotlib
pyyaml
```

---

## 15. Suggested schedule

Adjust to the course deadline.

| Week | Work | Deliverable |
|---|---|---|
| 1 | Download ESTA, load Inferno files, inspect frames and rounds | Exploration notebook, confirmed field names |
| 2 | Cleaning, feature extraction, match-level split | Cached feature tensors and splits |
| 3 | Models 0, 1, 2; evaluation code | Baseline results table |
| 4 | GRU training and tuning | GRU results on validation set |
| 5 | Experiments E1–E5, breakdowns, bootstrap | Final results tables and figures |
| 6 | E6/E7 if time allows, case studies, write-up | Report and presentation |

---

## 16. References

- Xenopoulos, P. & Silva, C. (2022). *ESTA: An Esports Trajectory and Action Dataset.* arXiv:2209.09861. https://arxiv.org/abs/2209.09861
- ESTA data repository: https://github.com/pnxenopoulos/esta
- awpy parser: https://github.com/pnxenopoulos/awpy
- Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* (GRU)
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
