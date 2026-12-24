"""The method must recover known truths from simulated matches, and stay quiet when there is nothing to find."""
import numpy as np
import pytest

import sim
from dotasolved import config
from dotasolved.builds import OTHER, Engine, base_parts, intended, major_items
from dotasolved.results import placebo, replicate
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
    rec = e.recommend(("item", 1, 1, 1), ("item_done", 1, 1, 1))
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


def test_one_player_spamming_a_hero_widens_the_interval():
    rng = np.random.default_rng(0)
    r = np.repeat(rng.choice([-.5, .5], 10), 20)
    mk = lambda who: Decision(("x", 1, 1), "f", ["a"] * 200, r, np.full(200, .5), who)
    assert mk(list(np.repeat(range(10), 20))).summary()[3][0] > 5 * mk(list(range(200))).summary()[3][0]


def test_small_samples_say_not_enough_data(big):
    e = Engine(sim.simulate(80, seed=5))
    e.run()
    assert e.recommend(("item", 1, 1, 1))["status"] == "none"


def test_quick_upgrades_do_not_take_a_slot():
    assert major_items([(600, "yasha"), (800, "manta")]) == [(800, "manta")]
    assert major_items([(600, "yasha"), (1500, "manta")]) == [(600, "yasha"), (1500, "manta")]
    assert major_items([(600, "blink"), (900, "blink"), (100, "tango")]) == [(600, "blink")]


def test_unfinished_items_are_read_from_their_parts():
    class R:  # noqa
        buys = [(900, "relic")]
    assert "relic" in base_parts("radiance")
    assert intended(R, 800, ["radiance", "manta"]) == "radiance"
    assert intended(R, 950, ["radiance", "manta"]) is None


def planted(gain, seed, k=60, n=600):
    """k decisions between a and b with random win chances; b is better by `gain`."""
    rng, ds = np.random.default_rng(seed), []
    for h in range(k):
        c, b = rng.uniform(.3, .7, n), rng.random(n) < .4
        ds.append(Decision(("x", h, 1), "x", ["b" if x else "a" for x in b], (rng.random(n) < c + gain * b) - c, c,
                           list(range(n)), match=np.arange(n) * 10))
    fits, w = fit_family(ds)
    e = Engine.__new__(Engine)
    e.decisions, e.fits, e.weights = {"x": ds}, {d.key: f for d, f in zip(ds, fits)}, {"x": w}
    return e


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
    e = Engine.__new__(Engine)
    e.fits = {d.key: fit_family([d], np.eye(11)[0])[0][0]}  # no differences allowed
    assert e.recommend(d.key)["order"] == ["a", "b", "c"]
