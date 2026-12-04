"""Features on a synthetic round: labels, round-end exclusion, causality."""
import copy

import numpy as np
import pytest

from src.features import ALL_FEATURES, CONTEXT_FEATURES, POSITION_FEATURES, round_features

RATE = 128
T0 = 10_000          # freeze end
STEP = 64            # 0.5 s
SITES = {"A": (0.0, 0.0, 0.0), "B": (3000.0, 0.0, 0.0)}   # NEAR_SITE_RADIUS is 1000


def player(sid, alive=True, hp=100, bomb=False, zone=False, kit=False, x=0.0, spotters=()):
    return {"steamID": sid, "isAlive": alive, "hp": hp if alive else 0, "armor": 100 if alive else 0,
            "hasHelmet": alive, "equipmentValue": 4000, "hasDefuse": kit and alive,
            "hasBomb": bomb and alive, "isInBombZone": zone and alive,
            "x": x, "y": 0.0, "z": 0.0, "velocityX": 3.0, "velocityY": 4.0, "velocityZ": 0.0,
            "spotters": list(spotters)}


def make_round(n_frames=60, end_frame=50, plant_frame=None, winner="CT", kill_frame=20):
    frames = []
    for j in range(n_frames):
        ct_dead = j >= kill_frame  # one CT player dies at kill_frame
        # CT players stand on a line from site A (x = 0) towards site B (x = 3000); T players stand on A
        ct = [player(i, alive=not (i == 0 and ct_dead), kit=True, x=500.0 * i) for i in range(5)]
        t = [player(10 + i, bomb=(i == 0), zone=(j >= 30), spotters=(1,) if i == 0 else ()) for i in range(5)]
        frames.append({
            "tick": T0 + j * STEP,
            "bomb": None if j == 3 else {"x": 3000.0 if j >= 10 else 0.0, "y": 0.0, "z": 0.0},
            "bombsite": "A" if plant_frame is not None and j >= plant_frame else "",
            "smokes": [{}] * (j % 3), "fires": [],
            "ct": {"players": ct, "totalUtility": 8},
            "t": {"players": t, "totalUtility": 10},
        })
    return {
        "roundNum": 17, "ctScore": 9, "tScore": 7,
        "freezeTimeEndTick": T0,
        "bombPlantTick": None if plant_frame is None else T0 + plant_frame * STEP,
        "endTick": T0 + end_frame * STEP,
        "winningSide": winner,
        "ctFreezeTimeEndEqVal": 25_000, "tFreezeTimeEndEqVal": 21_000,
        "frames": frames,
        "kills": [{"tick": T0 + kill_frame * STEP, "victimSide": "CT"}],
        "damages": [{"tick": T0 + (kill_frame - 1) * STEP}, {"tick": T0 + kill_frame * STEP}],
        "grenades": [{"throwTick": T0 + 5 * STEP, "throwerSide": "T"},
                     {"throwTick": T0 + 40 * STEP, "throwerSide": "CT"}],
    }


@pytest.mark.parametrize("winner,y", [("CT", 1), ("T", 0)])
def test_label_broadcast_to_every_frame(winner, y):
    out = round_features(make_round(winner=winner), RATE)
    assert len(out["y"]) == 60
    assert (out["y"] == y).all()


def test_round_end_excluded_and_after_scored_frames():
    out = round_features(make_round(n_frames=60, end_frame=50, plant_frame=35), RATE)
    phase, scored = out["phase"], out["scored"]
    assert (scored == (phase != "round_end")).all()
    assert scored.sum() == 50
    assert not scored[50:].any() and scored[:50].all()
    assert (phase[:35] == "live").all() and (phase[35:50] == "planted").all()


def test_late_plant_never_planted():
    rnd = make_round(end_frame=50, plant_frame=55)
    out = round_features(rnd, RATE)
    assert out["planted"].sum() == 0 and out["site_a"].sum() == 0


def test_frame_values():
    out = round_features(make_round(plant_frame=35, kill_frame=20), RATE)
    assert out["ct_alive"][19] == 5 and out["ct_alive"][20] == 4
    assert out["ct_hp"][20] == 400 and out["ct_eq_val"][20] == 16_000   # dead player's equipment excluded
    assert out["ct_defuse_kits"][20] == 4
    assert out["bomb_carrier_alive"][0] == 1
    assert out["carrier_in_bombzone"][29] == 0 and out["carrier_in_bombzone"][30] == 1
    assert out["t_round"][10] == pytest.approx(5.0)
    assert out["clock_left"][10] == pytest.approx(110.0)
    assert out["clock_left"][35] == pytest.approx(40.0)        # bomb clock after the plant
    assert out["site_a"][35] == 1 and out["site_a"][34] == 0
    for name in CONTEXT_FEATURES:
        assert len(set(out[name])) == 1                          # constant within the round
    assert out["second_half"][0] == 1 and out["overtime"][0] == 0


def test_history_values():
    out = round_features(make_round(kill_frame=20), RATE)
    # change vs. the frame exactly 2 s (4 frames) earlier
    assert out["ct_dhp_2s"][19] == 0 and out["ct_dhp_2s"][20] == -100
    assert out["ct_dhp_2s"][23] == -100 and out["ct_dhp_2s"][24] == 0
    assert out["ct_dalive_5s"][20] == -1 and out["ct_dalive_5s"][30] == 0
    assert out["ct_deaths_10s"][19] == 0 and out["ct_deaths_10s"][20] == 1
    assert out["ct_deaths_10s"][40] == 0
    assert out["s_since_kill"][19] == pytest.approx(9.5)          # no kill yet: time since freeze end
    assert out["s_since_kill"][20] == 0 and out["s_since_kill"][24] == pytest.approx(2.0)
    assert out["s_since_damage"][19] == 0
    assert out["t_nades_thrown"][4] == 0 and out["t_nades_thrown"][5] == 1
    assert out["ct_nades_thrown"][39] == 0 and out["ct_nades_thrown"][40] == 1


def test_features_are_causal():
    """Changing anything after frame k must not change features at frames <= k."""
    base = make_round(kill_frame=40)
    k = 25
    future = copy.deepcopy(base)
    for f in future["frames"][k + 1:]:
        for p in f["t"]["players"]:
            p.update(isAlive=False, hp=0, armor=0, hasBomb=False)
    future["kills"].append({"tick": T0 + (k + 3) * STEP, "victimSide": "T"})
    future["damages"].append({"tick": T0 + (k + 1) * STEP})
    future["grenades"].append({"throwTick": T0 + (k + 2) * STEP, "throwerSide": "T"})
    for f in future["frames"][k + 1:]:
        f["bomb"] = {"x": 9999.0, "y": 0.0, "z": 0.0}
        f["ct"]["players"][1]["x"] = 2999.0
    a, b = round_features(base, RATE, SITES), round_features(future, RATE, SITES)
    for name in ALL_FEATURES:
        np.testing.assert_array_equal(a[name][: k + 1], b[name][: k + 1], err_msg=name)
    assert not np.array_equal(a["t_alive"], b["t_alive"])   # the change itself is visible later


def test_position_values():
    out = round_features(make_round(kill_frame=20), RATE, SITES)
    # CT at x = 0, 500, 1000, 1500, 2000; player at x = 0 dies at frame 20. "Near" is strictly < 1000.
    assert out["ct_dist_a_min"][19] == 0 and out["ct_dist_a_min"][20] == 500
    assert out["ct_dist_a_mean"][19] == pytest.approx(1000) and out["ct_dist_a_mean"][20] == pytest.approx(1250)
    assert out["ct_dist_b_min"][19] == 1000 and out["ct_dist_b_mean"][19] == pytest.approx(2000)
    assert out["ct_near_a"][19] == 2 and out["ct_near_a"][20] == 1 and out["ct_near_b"][19] == 0
    assert out["ct_spread"][19] == pytest.approx(600)            # mean distance to the team centroid
    assert out["ct_speed"][19] == pytest.approx(5)               # horizontal: sqrt(3^2 + 4^2)
    assert out["t_near_a"][0] == 5 and out["t_dist_a_mean"][0] == 0
    assert out["t_spotted"][0] == 1 and out["ct_spotted"][0] == 0
    assert out["bomb_dist_a"][9] == 0 and out["bomb_dist_b"][10] == 0 and out["bomb_dist_a"][10] == 3000


def test_bomb_position_missing_carries_last_value():
    out = round_features(make_round(), RATE, SITES)   # frame 3 has no bomb position
    assert out["bomb_dist_a"][3] == out["bomb_dist_a"][2] and out["bomb_dist_b"][3] == out["bomb_dist_b"][2]


def test_side_with_nobody_alive_gets_zeros():
    rnd = make_round()
    for p in rnd["frames"][5]["t"]["players"]:
        p.update(isAlive=False, hp=0)
    out = round_features(rnd, RATE, SITES)
    for name in [n for n in POSITION_FEATURES if n.startswith("t_")]:
        assert out[name][5] == 0, name


def test_position_features_need_sites():
    out = round_features(make_round(), RATE)            # no sites: position group left at zero
    for name in POSITION_FEATURES:
        assert not out[name].any(), name
