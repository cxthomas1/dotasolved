import copy
import json
from pathlib import Path

import pytest

from dotasolved import config
from dotasolved.constants import load
from dotasolved.normalize import Skip, clock_offset, level_times, normalize

RAW = json.loads((Path(__file__).parent / "fixtures/match_7490235544.json").read_text())


@pytest.fixture
def match():
    """A real parsed match from odota/core's tests (MIT), relabelled as a current ranked game."""
    m = copy.deepcopy(RAW)
    m.update(lobby_type=7, game_mode=22, start_time=config.PATCH_START + 10)
    for p in m["players"]:
        p["lane_role"] = 1
    return m


def test_real_match(match):
    r = normalize(match, 75)
    assert len(r["players"]) == 10 and r["rank"] == 75
    names = {v["id"]: k for k, v in load()["items"].items()}
    for p in r["players"]:
        assert names[p["buys"][0][1]] in load()["items"]
    for side in (0, 1):
        assert sorted(p["pos"] for p in r["players"] if p["rad"] == side) == [1, 2, 3, 4, 5]


def test_clock_is_shifted_only_when_it_runs_past_the_end(match):
    assert clock_offset(match) == 0  # the log starts late, but its clock fits the match length
    for p in match["players"]:
        for e in p["purchase_log"]:
            e["time"] += 90
    assert clock_offset(match) == 90
    match["players"][0]["purchase_log"][0]["time"] = -30  # bought before the horn, so the clock is right
    assert clock_offset(match) == 0


def test_stacks_renames_and_paired_abilities(match):
    p, ids = match["players"][0], {a["key"]: int(i) for i, a in load()["abilities"].items()}
    p["purchase_log"][:0] = [{"time": -80, "key": "tango", "charges": 6}, {"time": -80, "key": "tango"},
                             {"time": -80, "key": "enchanted_mango", "charges": 2}]
    p["neutral_item_history"] = [{"time": 960, "item_neutral": "guardian_shell"}]
    p["ability_upgrades_arr"] = [ids["kez_falcon_rush"], ids["kez_echo_slash"]]
    r = normalize(match)["players"][0]
    names = {v["id"]: k for k, v in load()["items"].items()}
    assert [names[k] for t, k in r["buys"][:5]] == ["tango"] * 3 + ["enchanted_mango"] * 2
    assert r["neutral"][0][1] == "defiant_shell" in load()["items"]
    assert r["skills"] == [ids["kez_echo_slash"]] * 2


def test_missing_gold_is_dropped(match):
    match["players"][4]["gold_t"] = None
    with pytest.raises(Skip, match="gold"):
        normalize(match)


@pytest.mark.parametrize("change,reason", [
    ({"lobby_type": 0}, "not ranked"), ({"game_mode": 23}, "not ranked All Pick"),
    ({"start_time": config.PATCH_START - 1}, "older patch"), ({"duration": 400}, "under 10 minutes"),
    ({"version": None}, "not parsed")])
def test_filters(match, change, reason):
    match.update(change)
    with pytest.raises(Skip, match=reason):
        normalize(match)


def test_abandon_is_dropped(match):
    match["players"][3]["leaver_status"] = 3
    with pytest.raises(Skip, match="abandoned"):
        normalize(match)


def test_api_position_wins_over_our_estimate(match):
    for i, p in enumerate(match["players"]):
        p["position_est"] = i % 5 + 1
    assert [p["pos"] for p in normalize(match)["players"]] == [1, 2, 3, 4, 5] * 2


def test_xp_table_is_the_current_patch():
    assert load()["xp"][1] == 250 and load()["xp"][-1] == 66600


def test_level_times_interpolate():
    t = level_times([0, 250, 1200, 1300], [0, 60, 120, 180], 0, 4, 200)
    assert t[0] == 0 and t[1] == 60 and 60 < t[2] < 120 and t[3] == 120 and t[4] is None


def test_the_final_inventory_is_kept_without_empty_slots(match):
    match["players"][0].update(item_0=1, item_1=0, item_5=48, backpack_2=36)
    p = normalize(match, 75)["players"][0]
    assert p["end"] == [1, 48] and p["bag"] == [36]  # the backpack is no build slot
