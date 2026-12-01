"""Phase rules and labels from src.clean."""
import pytest

from src.clean import frame_phase, is_planted, round_label


def rnd(plant=None, end=1000, winner="CT"):
    return {"roundNum": 1, "bombPlantTick": plant, "endTick": end, "winningSide": winner}


def test_phase_without_plant():
    r = rnd()
    assert frame_phase(0, r) == "live"
    assert frame_phase(999, r) == "live"
    assert frame_phase(1000, r) == "round_end"
    assert frame_phase(1500, r) == "round_end"


def test_phase_with_plant():
    r = rnd(plant=600)
    assert frame_phase(599, r) == "live"
    assert frame_phase(600, r) == "planted"
    assert frame_phase(999, r) == "planted"
    assert frame_phase(1000, r) == "round_end"


def test_late_plant_is_not_planted():
    # plant recorded after the round ended (seen twice in Stage A)
    r = rnd(plant=1100)
    assert not is_planted(r)
    assert frame_phase(1050, r) == "round_end"
    assert frame_phase(1200, r) == "round_end"
    assert all(frame_phase(t, r) == "live" for t in range(0, 1000, 64))


def test_label():
    assert round_label(rnd(winner="CT")) == 1
    assert round_label(rnd(winner="T")) == 0
    with pytest.raises(ValueError):
        round_label(rnd(winner=""))
