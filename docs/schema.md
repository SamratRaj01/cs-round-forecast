# ESTA schema (confirmed)

Confirmed on 2026-11-19 from the five Stage A Inferno demos (3 LAN, 2 Online): 154 rounds, 29,941 frames. **LAN and Online files have identical keys.** Re-check the counts and caveats below once all Inferno demos are downloaded.

Scripts used: one-off inspection scripts (not kept in the repo); `src/load.py` will encode what is written here.

---

## File

- `data/raw/{lan,online}/<demoId>.json.xz`: xz-compressed JSON produced by awpy 1.x.
- 1.2–4.6 MB compressed, 70–115 MB as JSON. `json.load` takes about 1 s and peaks at about 1 GB RAM, so process one file at a time.

## Top level

| Key | Type | Notes |
|---|---|---|
| `clientName` | str | always `"GOTV Demo"` |
| `mapName` | str | `"de_inferno"` |
| `tickRate` | int | **127 or 128**. Always convert ticks to seconds with this value. |
| `playbackTicks`, `playbackFramesCount`, `parsedToFrameIdx` | int | can be 0; not reliable |
| `parserParameters` | dict | not reliable (says `parseFrames: false`, yet frames exist) |
| `serverVars` | dict | partly broken: `roundTime` and `bombTimer` are 0. `freezeTime` 20 and `maxRounds` 30 look right. Use game constants instead (1:55 round, 40 s bomb). |
| `matchPhases` | dict of tick lists | `roundStarted`, `roundFreezetimeEnded`, `roundEnded`, `teamSwitch`, … Not needed; each round has its own ticks. |
| `matchmakingRanks` | list | empty |
| `playerConnections` | list of `{tick, action, steamID}` | connects and disconnects |
| `gameRounds` | list | rounds, see below |
| `matchId` | str (UUID) | **series ID: the split key** |
| `demoId` | str (UUID) | equals the filename |
| `competitionName` | str | e.g. `"PGL Major Stockholm 2021"` |
| `hltvUrl` | str | HLTV match page |
| `matchDate` | int | Unix epoch in **milliseconds** |
| `matchName` | str | e.g. `"vitality-vs-evil-geniuses-pgl-major-stockholm-2021"` |

The last six keys come **after** `gameRounds` in the file. They can only be read from a fully downloaded file, not from the manifest header scan.

**Full-Inferno check (2026-11-28, all 289 demos):** every file has a `matchId`, and all 289 are distinct, so there is **exactly one Inferno demo per match** (124 LAN + 165 Online matches, none spanning both subsets). `hltvUrl` is also unique. Five `matchName` values appear twice, but each pair has different dates, `matchId`s and HLTV URLs: they are rematches between the same teams at the same event (e.g. groups and playoffs), so they count as separate matches. No duplicate demos. Dates: 2021-01-19 to 2022-05-22, 27 competitions.

## Round (`gameRounds[i]`)

| Key | Type | Notes | Use |
|---|---|---|---|
| `roundNum` | int | 1, 2, …; 41 seen with overtime | context |
| `isWarmup` | bool | all False in sample | cleaning |
| `startTick` | int | start of freeze time; can be negative in round 1 | — |
| `freezeTimeEndTick` | int | first frame is 0–63 ticks (< 0.5 s) after this tick; frames sit on a fixed grid | phase |
| `bombPlantTick` | int or null | null if no plant | phase (only once the plant has happened) |
| `endTick` | int | round decided; round-end phase starts here | phase / mask |
| `endOfficialTick` | int | end of the 5 s round-end period | — |
| `ctScore`, `tScore` | int | score at round start of the team **currently** on CT / T | context |
| `endCTScore`, `endTScore` | int | score after the round | **leak** |
| `ctTeam`, `tTeam` | str | team names | — |
| `winningSide` | `"CT"` / `"T"` | | **label** |
| `winningTeam`, `losingTeam` | str | | **leak** |
| `roundEndReason` | str | `CTWin`, `TargetBombed`, `TerroristsWin`, `BombDefused`, `TargetSaved` | **leak** (analysis only) |
| `ctRoundStartEqVal`, `tRoundStartEqVal` | int | team equipment at start of freeze time, **before** buying (what survived the last round) | context (option) |
| `ctFreezeTimeEndEqVal`, `tFreezeTimeEndEqVal` | int | team equipment at freeze end, **after** buying. Equals the first frame's `teamEqVal` in 149/154 rounds. | context (proposed) |
| `ctRoundSpendMoney`, `tRoundSpendMoney` | int | may include purchases made after freeze end | avoid |
| `ctBuyType`, `tBuyType` | str | `Full Buy`, `Semi Buy`, `Semi Eco`, `Full Eco` (HLTV style, parser-defined) | avoid; derive our own buckets |
| `ctSide`, `tSide` | dict | `{teamName, players: [{playerName, steamID}]}` roster | — |
| `kills`, `damages`, `grenades`, `bombEvents`, `weaponFires`, `flashes` | list | events, see below | history features |
| `frames` | list | 2 Hz snapshots | features |

**Sides and scores.** `ctTeam` switches at round 16. In overtime, sides switch after the first 3 rounds of each overtime (seen at rounds 34 and 40) and are kept at the start of the next overtime. Score carry-over and side swaps were consistent in all 154 rounds, with no round-number gaps.

## Frame (`frames[j]`)

| Key | Type | Notes |
|---|---|---|
| `tick` | int | consecutive frames are 64 ticks apart in 98% of steps (≈0.5 s); occasional gaps up to 80 ticks |
| `seconds` | float | **seconds since the current phase began**: since `freezeTimeEndTick` before a plant, since `bombPlantTick` after it (exact match, 0.000 s error). Keeps counting through round end. |
| `clockTime` | str `MM:SS` | round clock (from 01:55) before a plant; bomb clock (from 00:40) after it |
| `isKillFrame` | bool | always False: there are no extra kill frames |
| `bombPlanted` | bool | agrees exactly with `tick >= bombPlantTick` |
| `bombsite` | str | `""`, `"A"`, `"B"`; set only once planted |
| `bomb` | `{x, y, z}` | bomb position (carried, dropped or planted) |
| `smokes` | list of `{grenadeEntityID, startTick, x, y, z}` | active smokes, 0–6 per frame |
| `fires` | list of `{uniqueID, x, y, z}` | active fires, 0–6 per frame |
| `projectiles` | list of `{projectileType, x, y, z}` | grenades in flight |
| `ct`, `t` | dict | team objects, see below |

### No freeze-time frames

The first frame of every round is within half a second after `freezeTimeEndTick` (offset 0–63 ticks; exactly 0 in only 1 of 154 rounds). Freeze end is normally 20 s after `startTick` and up to 200 s after it when a timeout was called. **The data has no frames during freeze time.**

### Phases (derived, not a field)

| Phase | Rule | Frames in sample |
|---|---|---|
| live | `freezeTimeEndTick ≤ tick < (bombPlantTick or endTick)` | 23,491 (78%) |
| planted | `bombPlantTick ≤ tick < endTick` | 4,963 (17%) |
| round end | `tick ≥ endTick` | 1,487 (5%), **excluded** from loss and metrics |

The round-end phase has 9–10 frames (5 s) in every round except the **last round of a map**, which has 0 because the demo stops at `endTick`.

**Late plants.** 2 of 154 rounds have `bombPlantTick ≥ endTick`: a plant 0.7 s after time ran out, and one 5 s after the round was won. **A round counts as planted only if `bombPlantTick < endTick`.** Checking `tick ≥ endTick` first, as in the table above, handles these at frame level.

**Sampling.** The longest gap between consecutive frames is 0.71 s, so no resampling is needed.

## Team (`frame.ct`, `frame.t`)

| Key | Type | Notes |
|---|---|---|
| `side` | str | `"CT"` / `"T"`, always matches the key |
| `teamName` | str | |
| `teamEqVal` | int | sum of `equipmentValue` over **all** listed players, **including dead ones**. It differs from the alive-only sum in 53% of frames, so compute our own sum over alive players. |
| `alivePlayers` | int | equals the count of `isAlive` |
| `totalUtility` | int | sum of the players' `totalUtility` (grenades held); dead players count 0 |
| `players` | list or null | normally 5 entries; null in 5 frames (see below) |

- **Player order is shuffled between frames** (it differed from the first frame in 29,782 of 29,941 frames). Never index players by list position. Aggregate them, or key them by `steamID`.
- In the last round of a map, players who leave the server disappear from the list. T had 2–4 entries after all T players were dead. These frames are still scored (`tick < endTick`) because the bomb was planted and CT still had to defuse. No alive player was ever missing from the list.
- **`players` can be `null`** (found on 2026-12-01 when re-running the EDA on the training split): 5 frames in 289 demos, all on the T side, in the last 2–3 frames of a map's last round after every T player had died (2 training demos; CT won both rounds). Treat null as an empty list, which gives the correct 0 T alive. `src/features.py` and `src/clean.py` already do this (`team["players"] or []`).

## Player (44 keys)

| Group | Keys |
|---|---|
| Identity | `steamID`, `name`, `team`, `side` |
| Position | `x`, `y`, `z`, `velocityX`, `velocityY`, `velocityZ`, `viewX`, `viewY` |
| Health | `isAlive`, `hp`, `armor`, `hasHelmet` |
| Equipment | `activeWeapon`, `inventory`, `totalUtility`, `equipmentValue`, `equipmentValueFreezetimeEnd`, `equipmentValueRoundStart`, `hasDefuse`, `hasBomb` |
| Money | `cash`, `cashSpendThisRound`, `cashSpendTotal` |
| Flags | `isBlinded`, `isAirborne`, `isDucking`, `isDuckingInProgress`, `isUnDuckingInProgress`, `isDefusing`, `isPlanting`, `isReloading`, `isInBombZone`, `isInBuyZone`, `isStanding`, `isScoped`, `isWalking`, `isUnknown` (always False) |
| Other | `spotters` (list of steamIDs that can see this player), `ping`, `zoomLevel` |

- `inventory`: list of `{weaponName, weaponClass, ammoInMagazine, ammoInReserve}`. It is `null` for dead players and, rarely, for alive ones (43 cases), so treat null as empty. `weaponClass` takes the values `Grenade`, `Pistols`, `Rifle`, `SMG`, `Equipment`, `Heavy`.
- `totalUtility` equals the number of `Grenade` items in `inventory`.
- **Dead players**: `hp` 0, `armor` 0, `hasHelmet`, `hasDefuse`, `hasBomb` and `isInBombZone` False, `totalUtility` 0, `inventory` null, `activeWeapon` `""`. However, **`equipmentValue` keeps its value from before death.**
- `ping`: LAN median 5 ms, Online median 23 ms. **Don't use as a feature**: it reveals the subset.
- **`isInBombZone` is only set for the bomb carrier.** 979 of the 982 alive-player True values belong to the player with `hasBomb`, and it is never True for CT. It is usable only as "bomb carrier is in a bomb zone". Bomb-zone presence for anyone else needs positions and site polygons.

## Events (round-level lists)

All events in the sample fall within `[startTick, endOfficialTick]`. **At frame t, only use events with `tick ≤ frame tick`.**

| List | Per round (sample) | Time key | Notes |
|---|---|---|---|
| `kills` | ~6.4 | `tick` | `attacker*`, `victim*`, `assister*` (`SteamID`, `Name`, `Team`, `Side`, `X/Y/Z`, `ViewX/Y`), `isSuicide`, `isTeamkill`, `isWallbang`, `penetratedObjects`, `isFirstKill`, `isHeadshot`, `victimBlinded`, `attackerBlinded`, `flashThrower*`, `noScope`, `thruSmoke`, `distance`, `isTrade`, `playerTraded*`, `weapon`, `weaponClass`. `attackerSide` can be null (world or bomb damage); there are teamkills. **Count deaths by `victimSide`.** |
| `damages` | ~27 | `tick` | `attacker*`, `attackerStrafe`, `victim*`, `weapon`, `weaponClass`, `hpDamage`, `hpDamageTaken` (capped at the HP left), `armorDamage`, `armorDamageTaken`, `hitGroup`, `isFriendlyFire`, `distance`, `zoomLevel` |
| `grenades` | ~22 | **`throwTick`** (there is no `tick` key) | `destroyTick` (future at throw time, so don't use it), `thrower*`, `grenadeType`, `grenadeX/Y/Z`, `entityId`. Types: `Flashbang`, `Smoke Grenade`, `HE Grenade`, `Molotov`, `Incendiary Grenade`, `Decoy Grenade` |
| `bombEvents` | ~1.7 | `tick` | `player*`, `bombSite`, `bombAction` ∈ `plant_begin`, `plant`, `plant_abort`, `defuse_start`, `defuse`, `defuse_aborted` (there is no explode event) |
| `weaponFires` | ~146 | `tick` | `player*`, `playerStrafe`, `weapon`, `weaponClass`, `ammoInMagazine`, `ammoInReserve`, `zoomLevel` |
| `flashes` | ~11 | `tick` | `attacker*` = thrower, `player*` = flashed player, `flashDuration` |

All events also carry `seconds` and `clockTime`, which follow the same rules as frames.

## Never use as model inputs

- `winningSide` (label only), `winningTeam`, `losingTeam`, `roundEndReason`, `endCTScore`, `endTScore`
- `endTick`, `endOfficialTick` (they give away the round length); `bombPlantTick` before the plant happens (use `frame.bombPlanted`)
- `ctRoundSpendMoney`, `tRoundSpendMoney`, `ctBuyType`, `tBuyType`
- any event with `tick` later than the current frame; grenade `destroyTick`
- `matchPhases` (holds future round boundaries)
- `ping` (reveals LAN vs Online)

## README §5 features → fields

| Feature | Source |
|---|---|
| seconds since phase began | `frame.seconds` |
| phase one-hot | derived: live / planted (no freeze frames exist) |
| bomb not planted / A / B | `frame.bombsite` |
| bomb carrier alive | any alive T player with `hasBomb` |
| active smokes / fires | `len(frame.smokes)`, `len(frame.fires)` |
| players alive | `team.alivePlayers` |
| total HP, armor, helmets | Σ `hp`, `armor`, `hasHelmet` (dead players are already 0) |
| current equipment value | Σ `equipmentValue` over **alive** players (not `teamEqVal`) |
| grenades remaining | `team.totalUtility` |
| ~~players in a bomb zone~~ → bomb carrier in a bomb zone | any alive T with `hasBomb` and `isInBombZone` (the flag is carrier-only) |
| defuse kits (CT) | Σ `hasDefuse` |
| round number, score | `roundNum`, `ctScore`, `tScore` |
| half | derived from `roundNum`: 1–15, 16–30, 31+ (overtime) |
| start-of-round equipment value | `ctFreezeTimeEndEqVal`, `tFreezeTimeEndEqVal` (proposed) |
| HP / players-alive change | differences between frames |
| seconds since last kill / damage | `kills.tick`, `damages.tick` ≤ frame tick |
| kills by each side, last 10 s | `kills`, grouped by `victimSide` |
| grenades thrown so far | `grenades.throwTick`, grouped by `throwerSide` |

## Full Inferno statistics (289 demos, 2026-11-28)

- 7,647 rounds, all kept by the provisional cleaning rules; 1.47m scored frames.
- **CT won 51.0% of rounds**, so Inferno is close to balanced. The 61% in the Stage A sample below was sampling noise from 5 matches. Match-level CT rate ranges 0.15–0.89.
- 56% of rounds had a plant (README's ~30% was an all-map estimate).
- Training-split caveats (2026-11-28): two Online demos have first frames 0.5–1.0 s after freeze end and frame gaps up to 1.04 s. Four rounds have a mid-round disconnect of a live player, who then vanishes from the list with no kill event. `*FreezeTimeEndEqVal` is 0 in two last-of-map rounds (parser error). Buying continues after freeze end, so first-frame equipment differs from `*FreezeTimeEndEqVal` by over $1,000 in ~1.6% of rounds.
- No healing: team HP never rises within a round.

## Sample statistics (5 demos, not representative)

- CT won 94 of 154 rounds (**61%**). Inferno is CT-sided; the 54% in the README is the all-map figure.
- 75 of 154 rounds (49%) had a bomb plant; the README's ~30% is also an all-map estimate.
- Frames per round: median 200, range 50–316 (scored frames: median 192, range 40–306).

More in `notebooks/01_explore.ipynb` (EDA) and `results/figures/eda/`.
