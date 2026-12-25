"""The method must recover known truths from simulated matches, and stay quiet when there is nothing to find."""
from collections import defaultdict

import numpy as np
import pytest

import sim
from dotasolved import config
from dotasolved.builds import base_parts, common_core, Engine, intended, major_items, OTHER
from dotasolved.results import inclusion, placebo, replicate
from dotasolved.shrink import Decision, fit_family


@pytest.fixture(scope="module")
def big():
    recs = sim.simulate(2200, seed=1)
    e = Engine(recs)
    e.run()
    return recs, e


def test_raw_win_rate_is_fooled_and_the_method_is_not(big):
    recs, e = big
    raw = sim.win_rate(recs, "bought")
    assert max(raw, key=raw.get) == "radiance"  # worthless, but bought when ahead
    rec = e.recommend(("item", 1, 1, 1))
    edge = {o["id"]: o for o in rec["options"]}
    assert max(edge, key=lambda k: edge[k]["edge"]) == "maelstrom" == rec["pick"]
    assert edge["radiance"]["edge"] < 0.01
    assert edge["maelstrom"]["lo"] < 0.09 < edge["maelstrom"]["hi"] + 0.02  # true gain is about 9 points


def test_baseline_is_calibrated_out_of_fold(big):
    for b in big[1].base.check["bins"]:
        assert abs(b["predicted"] - b["actual"]) < 0.04


def test_prediction_never_looks_ahead(big):
    recs, e = big
    g = e.games[0]
    before = e.base.predict(g, 0, 600)
    k = g.at(600)
    saved = g.g.copy(), g.x.copy(), g.gold.copy()
    g.g[k + 1:] += 50; g.x[k + 1:] += 50; g.gold[:, k + 1:] += 50
    assert e.base.predict(g, 0, 600) == before
    g.g, g.x, g.gold = saved


def test_no_false_certainty_when_items_do_nothing():
    """40 decisions between worthless options: almost none may be called high confidence."""
    rng = np.random.default_rng(3)
    ds = []
    for h in range(40):
        n = 400
        c = rng.beta(3, 3, n)
        ds.append(Decision(("item", h, 1, 1), "item1", list(rng.choice(["a", "b", "c", "d"], n, p=[.4, .3, .2, .1])),
                           (rng.random(n) < c) - c, c, list(range(n))))
    fits, _ = fit_family(ds)
    high = switched = 0
    for f in fits:
        i = int(np.argmax(f.n))
        high += all(f.prob_above(f.pair(i, j)) >= .9 for j in range(4) if j != i)
        switched += any(f.prob_above(f.pair(j, i)) >= config.SWITCH_PROB for j in range(4) if j != i)
    assert high <= 1 and switched <= 2


def test_one_players_games_count_for_less():
    r = np.random.default_rng(0).choice([-.5, .5], 100)
    var = lambda who: Decision(("x", 1, 1), "f", ["a"] * 100, r, np.full(100, .5), who, skill=.12).summary()[3][0]
    alone, apart, uneven = var(["p"] * 100), var(list(range(100))), var(["p"] * 95 + list("abcde"))
    assert abs(alone - (.0025 + .12 ** 2)) < 2e-4 and abs(apart - .0025) < 1e-6 and uneven > .8 * alone


def test_a_pick_carried_by_one_player_is_not_recommended():
    d = Decision(("x", 1, 1), "x", ["a"] * 200, np.zeros(200), np.full(200, .5), ["p"] * 200)
    e = bare([d])
    assert e.recommend(d.key) == {"status": "none", "n": 200, "limit": "players"}


def test_changing_plans_mid_way_does_not_crown_worthless_items():
    """Items do nothing here. Players who get ahead switch to Radiance, those who fall behind to Maelstrom."""
    looked_better = 0
    for seed in range(4):
        e = items_only(sim.simulate(1500, seed=seed, effects=False, randomised=True, replan=.35))
        rec = e.recommend(("item", 1, 1, 1))
        edge = {o["id"]: o for o in rec["options"]}
        looked_better += edge["radiance"]["open"] > .02
        assert rec["grade"] != "high" and not rec["switched"], rec
    assert looked_better >= 3  # scoring from the opening alone is fooled, so the test means something


def test_small_samples_say_not_enough_data(big):
    e = Engine(sim.simulate(80, seed=5))
    e.run()
    assert e.recommend(("item", 1, 1, 1))["status"] == "none"
    assert e.decision(("item", 1, 1, 9), "item9", [(r, "bfury", 0) for r in e.rows[(1, 1)][:9]]) is None
    assert e.recommend(("item", 1, 1, 9)) == {"status": "none", "n": 9, "limit": "games"}


def test_a_finished_part_is_its_own_step():
    assert major_items([(600, "yasha"), (800, "manta")]) == [(600, "yasha"), (800, "manta")]
    assert major_items([(600, "yasha"), (610, "manta")]) == [(610, "manta")]  # bought in one trip
    assert major_items([(600, "blink"), (900, "blink"), (100, "tango")]) == [(600, "blink")]


def test_upgrades_do_not_look_good_for_being_finished_fast():
    """Half go Echo Sabre then Harpoon, half Battle Fury; nothing has any effect. Faster farmers upgrade sooner."""
    recs, rng = sim.simulate(1500, seed=8, effects=False, randomised=True), np.random.default_rng(8)
    for g in recs:
        for p in g["players"]:
            if p["h"] != sim.HERO:
                continue
            gold = np.array(p["gold"]) / 1000
            when = lambda need: int(np.argmax(gold >= need)) * 60 if gold[-1] >= need else None
            line = [("echo_sabre", 4), ("harpoon", 7)] if rng.random() < .5 else [("bfury", 5)]
            p["buys"] = [[-60, sim.ID["tango"]]] + [[when(c), sim.ID[k]] for k, c in line if when(c)]
    rec = items_only(recs).recommend(("item", 1, 1, 1))
    assert {o["id"] for o in rec["options"]} == {"echo_sabre", "bfury"}
    assert rec["grade"] != "high" and not rec["switched"]


def test_unfinished_items_are_read_from_their_parts():
    class R:  # noqa
        buys = [(900, "relic")]
    assert "relic" in base_parts("radiance")
    assert intended(R, 800, ["radiance", "manta"]) == "radiance"
    assert intended(R, 950, ["radiance", "manta"]) is None


def items_only(recs):
    """Only the item order of the simulated hero, to keep the tests quick."""
    e = Engine(recs)
    e.slot_info = defaultdict(list)
    e.item_order([(sim.HERO, sim.POS)])
    return e


def bare(ds, weights=None):
    """An engine that holds only these decisions."""
    e = Engine.__new__(Engine)
    e.decisions, e.asked = {"x": ds}, {}
    fits, w = fit_family(ds, weights)
    e.fits, e.weights = {d.key: f for d, f in zip(ds, fits)}, {"x": w}
    return e


def planted(gain, seed, k=60, n=600):
    """k decisions between a and b with random win chances; b is better by `gain`."""
    rng, ds = np.random.default_rng(seed), []
    for h in range(k):
        c, b = rng.uniform(.3, .7, n), rng.random(n) < .4
        ds.append(Decision(("x", h, 1), "x", ["b" if x else "a" for x in b], (rng.random(n) < c + gain * b) - c, c,
                           list(range(n)), match=np.arange(n) * 10))
    return bare(ds)


def test_promises_hold_in_the_other_half_of_the_matches():
    real, nothing = replicate(planted(.06, 1)), replicate(planted(0, 2))
    assert abs(real["promised"] - real["seen"]) < 3 * real["se"] and real["seen"] > .04
    assert nothing["promised"] < .01 and abs(nothing["seen"]) < 3 * nothing["se"]


def test_placebo_wipes_out_a_real_edge():
    e = planted(.10, 3)
    before = {k: e.recommend(k)["pick"] for k in e.fits}
    assert sum(v == "b" for v in before.values()) > 40  # really better, so the common pick is overruled
    p = placebo(e)
    assert p["high"] / p["decisions"] < .15
    assert {k: e.recommend(k)["pick"] for k in e.fits} == before  # the real verdicts are put back


def test_fallback_order_starts_with_the_pick_and_follows_popularity():
    rng = np.random.default_rng(0)
    lab = list(np.repeat(["a", "b", "c"], [400, 300, 200]))
    d = Decision(("x", 1, 1), "x", lab, rng.choice([-.5, .5], 900), np.full(900, .5), list(range(900)))
    assert bare([d], np.eye(11)[0]).recommend(d.key)["order"] == ["a", "b", "c"]  # no differences allowed


def test_keeping_the_old_artifact_ends_the_list():
    lab = ["a"] * 90 + ["b"] * 60 + ["c"] * 30 + ["keep"] * 120
    d = Decision(("artifact", 1, 1, 2), "artifact", lab, np.zeros(300), np.full(300, .5), list(range(300)))
    rec = bare([d], np.eye(11)[0]).recommend(d.key)
    assert rec["pick"] == "a" and rec["order"] == ["a", "b", "keep"] and rec["keep"]["n"] == 120


def test_starting_set_is_what_was_owned_at_the_horn():
    class R:
        buys = [(-80, "tango"), (-80, "ring_of_regen"), (-70, "headdress"), (0, "branches")]
    e = Engine.__new__(Engine)
    assert e.start_items(R) == ("headdress", "tango")
    R.buys = [(-80, "quelling_blade")] * 7
    assert e.start_items(R) is None  # more than the starting gold: something was sold back


def test_common_core_of_the_start():
    sets = [("branches", "branches", "tango")] * 40 + [("branches", "tango", "ward")] * 30 + [("boots",)] * 30
    assert common_core(sets) == {"tango": 1, "branches": 2}
    assert not common_core([(f"item{i}",) for i in range(10)])


def test_situational_items_are_listed():
    e = Engine(sim.simulate(400, seed=3))
    rows = e.rows[(1, 1)]
    assert {x["id"] for x in inclusion(rows, lambda k: k in sim.FIRST, floor=0.08)} == set(sim.FIRST)
