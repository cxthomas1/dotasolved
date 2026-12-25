"""The method must recover known truths from simulated matches, and stay quiet when there is nothing to find."""
from collections import defaultdict

import numpy as np
import pytest

import sim
from dotasolved import config
from dotasolved.constants import load
from dotasolved.builds import DIFFER, KEEP, OTHER, SHARED, Engine
from dotasolved.checks import placebo, power, replicate
from dotasolved.games import base_parts, common_core, intended, intended_boots, major_items, start_cores, start_items
from dotasolved.lists import ability_table, answers, final_build, later_items, matched, own_answers, second_build, small_items, sold
from dotasolved.shrink import Decision, HERO, ITEM, TAUS, fit_family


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


def bare(ds, learned=None):
    """An engine that holds only these decisions."""
    e = Engine.__new__(Engine)
    e.decisions, e.at, e.asked, e.trend = {ds[0].family: ds}, {d.key: d for d in ds}, {}, {}
    fits, w = fit_family(ds, learned, ds[0].key[0] in SHARED)
    e.fits, e.learned = {d.key: f for d, f in zip(ds, fits)}, {ds[0].family: w}
    e.start = {int(m): 0 for d in ds if d.match is not None for m in d.match}
    return e


def planted(gain, seed, k=60, n=600, name="talent"):
    """k decisions between a and b with random win chances; b is better by `gain`."""
    rng, ds = np.random.default_rng(seed), []
    for h in range(k):
        c, b = rng.uniform(.3, .7, n), rng.random(n) < .4
        ds.append(Decision((name, h, 1), name, ["b" if x else "a" for x in b], (rng.random(n) < c + gain * b) - c, c,
                           list(range(n)), match=np.arange(n)))
    return bare(ds)


def test_promises_hold_in_the_other_half_of_the_matches():
    real, nothing = (replicate(planted(g, s))["all"] for g, s in ((.06, 1), (0, 2)))
    assert abs(real["promised"] - real["seen"]) < 3 * real["se"] and real["seen"] > .04
    assert nothing["promised"] < .01 and abs(nothing["seen"]) < 3 * nothing["se"]


def test_placebo_wipes_out_a_real_edge():
    for name in ("talent", "enchant"):  # judged alone, and with item effects shared between heroes
        wiped_out(planted(.10, 3, name=name))


def wiped_out(e):
    before = {k: e.recommend(k)["pick"] for k in e.fits}
    assert sum(v == "b" for v in before.values()) > 40  # really better, so the common pick is overruled
    p = placebo(e)
    assert p["real_switched"] > 40 and p["switched"] < 4 and p["high"] < 6
    assert {k: e.recommend(k)["pick"] for k in e.fits} == before  # the real verdicts are put back


def test_fallback_order_starts_with_the_pick_and_follows_popularity():
    rng = np.random.default_rng(0)
    lab = list(np.repeat(["a", "b", "c"], [400, 300, 200]))
    d = Decision(("x", 1, 1), "x", lab, rng.choice([-.5, .5], 900), np.full(900, .5), list(range(900)))
    assert bare([d], np.eye(len(TAUS))[0]).recommend(d.key)["order"] == ["a", "b", "c"]  # no differences allowed


def test_keeping_the_old_artifact_ends_the_list():
    lab = ["a"] * 90 + ["b"] * 60 + ["c"] * 30 + ["keep"] * 120
    d = Decision(("artifact", 1, 1, 2), "artifact", lab, np.zeros(300), np.full(300, .5), list(range(300)))
    none = np.zeros((len(ITEM), len(HERO))); none[0, 0] = 1  # no differences allowed
    rec = bare([d], none).recommend(d.key)
    assert rec["pick"] == "a" and rec["order"] == ["a", "b", "keep"] and rec["keep"]["n"] == 120


def test_starting_set_is_what_was_owned_at_the_horn():
    class R:
        buys = [(-80, "tango"), (-80, "ring_of_regen"), (-70, "headdress"), (0, "branches")]
    assert start_items(R) == ("headdress", "tango")
    R.buys = [(-80, "quelling_blade")] * 7
    assert start_items(R) is None  # more than the starting gold: something was sold back


def test_common_core_of_the_start():
    sets = [("branches", "branches", "tango")] * 40 + [("branches", "tango", "ward")] * 30 + [("boots",)] * 30
    assert common_core(sets) == {"tango": 1, "branches": 2}
    assert not common_core([(f"item{i}",) for i in range(10)])


# --- the second pass: grading, starts, steps, lists -------------------------
def choice(counts, seed=0, key=("talent", 1, 1), gain=None):
    """One decision with these pick counts, even games, and optional true gains per option."""
    rng, gain = np.random.default_rng(seed), gain or {}
    lab = [l for l, n in counts.items() for _ in range(n)]
    p = np.array([.5 + gain.get(l, 0) for l in lab])
    n = len(lab)
    return Decision(key, key[0], lab, (rng.random(n) < p) - .5, np.full(n, .5), list(range(n)), match=np.arange(n))


def judged(counts, **kw):
    d = choice(counts, **kw)
    return bare([d]).recommend(d.key)


def test_without_a_common_alternative_the_pick_is_untested():
    r = judged({"a": 300, "b": 20})
    assert r["grade"] == "untested" and not r["tested"] and r["rival"] == "b"
    assert judged({"a": 300})["grade"] == "untested"
    assert judged({"a": 300, "b": 60})["grade"] != "untested"


def test_a_rare_option_is_a_rival_but_never_the_advice():
    for seed in range(5):
        r = judged({"a": 300, "b": 25}, seed=seed, gain={"b": .45})
        assert r["pick"] == "a" and r["grade"] != "high"


def test_medium_means_no_alternative_is_much_better():
    near, far = judged({"a": 6000, "b": 5000}), judged({"a": 200, "b": 100})
    assert near["grade"] == "medium" and near["reason"] == "close"
    assert far["grade"] == "low"


def test_a_large_real_gain_is_found_and_luck_is_not():
    e = planted(0, 5, k=30, n=2000)
    p = power(e, rounds=1)["talents"]["many"]
    assert p["n"] == 30 and p["10"] > .8 and p["5"] < p["10"]


def test_starts_are_grouped_by_how_common_they_are():
    a, b = ("branches", "branches", "tango"), ("circlet", "quelling_blade")
    sets = [a] * 40 + [("branches", "branches", "tango", "ward")] * 20 + [b] * 35 + [(f"x{i}",) for i in range(5)]
    got = start_cores(sets, 30)
    assert got[:60] == [a] * 60 and got[60:95] == [b] * 35 and got[95:] == [None] * 5
    mixed = start_cores(sets + [a + b] * 10, 30)
    assert mixed[-10:] == [None] * 10 and mixed[:95] == got[:95]  # fits two kinds, so it speaks for neither
    small = start_cores([a] * 50 + [("tango", "ward")] * 40, 30)
    assert small[-1] == ("tango", "ward") or small[-1] == ("tango",)  # a smaller kind inside a bigger one stays


def test_starts_outside_the_common_kinds_are_compared_but_never_advised():
    r = judged({"a": 200, DIFFER: 150}, key=("start", 1, 1), gain={DIFFER: .4})
    assert r["pick"] == "a" and r["grade"] == "low" and r["reason"] == "worse"


def test_shard_and_other_used_up_items_are_no_step():
    assert major_items([(600, "blink"), (900, "aghanims_shard"), (1500, "moon_shard"), (1600, "bfury")]) == [(600, "blink"), (1600, "bfury")]


class Fake:
    """A row with only what the lists need."""
    def __init__(self, buys, dur=2400, skills=(), lvl=25, hero=1, pos=1, foes=()):
        self.buys, self.hero, self.pos = sorted(buys), hero, pos
        self.majors = major_items(self.buys)
        self.p = {"skills": list(skills), "lvl": lvl, "rad": 1}
        self.g = type("G", (), {"dur": dur, "rec": {"players": [{"h": h, "rad": 0} for h in foes]}})


def test_boots_are_guessed_only_when_the_game_ended_right_after_the_part():
    r = Fake([(300, "boots"), (500, "gloves")], dur=600)
    assert intended_boots(r, 300, ["power_treads", "phase_boots"]) == "power_treads"
    r.g.dur = 1500
    assert intended_boots(r, 300, ["power_treads", "phase_boots"]) is None


def test_later_items_leave_out_parts_upgraded_soon_and_steps_of_the_build():
    rows = [Fake([(600, "blink"), (1200, "yasha"), (1400, "manta"), (1900, "lesser_crit")]) for _ in range(60)]
    got = later_items(rows, ["blink"])
    assert [x["id"] for x in got["items"]] == ["manta", "lesser_crit"] and got["n"] == 60
    assert got["items"][0]["by25"] == 1 and got["items"][1]["by25"] == 0
    assert later_items(rows[:20], [])["items"] == []


def test_small_items_show_copies_and_what_they_become():
    rows = [Fake([(120, "wraith_band"), (200, "wraith_band"), (400, "urn_of_shadows"), (900, "spirit_vessel")]) for _ in range(40)]
    got = {x["id"]: x for x in small_items(rows)}
    assert got["wraith_band"]["second"] == {"share": 1, "med": 3.3} and got["urn_of_shadows"]["into"] == "spirit_vessel"
    assert got["urn_of_shadows"]["second"] is None


def test_ability_table_follows_the_common_second_ability():
    own = load()["heroes"]["18"]["abilities"][:3]
    a, b, c = own
    one, two = [a, b, a, c, a, c, a, c, c, b, b, b], [a, b, a, b, a, b, a, b, c, c, c, c]
    rows = [Fake([], hero=18, skills=one) for _ in range(40)] + [Fake([], hero=18, skills=two) for _ in range(35)]
    got = ability_table(rows, a, b)
    ids = [s["id"] for s in got["steps"]]
    assert ids[:8] == two[:8] and got["n"] == 35


def test_answers_to_an_enemy_hero_are_found_and_nothing_else():
    rng, rows = np.random.default_rng(2), []
    for _ in range(3000):
        foes = rng.choice(np.arange(20, 60), 5, replace=False)
        rate = .5 if 33 in foes else .1
        buys = [(900, k) for k, p in (("bfury", rate), ("manta", .3)) if rng.random() < p]
        rows.append(Fake(buys, foes=foes))
    got = answers({(1, 1): rows})
    assert [(x["enemy"], x["item"]) for x in got["core"]] == [(33, "bfury")] and got["support"] == []


def test_answers_are_this_heros_only_if_its_own_games_show_them():
    pair = lambda enemy, rate, item="black_king_bar": {"enemy": enemy, "item": item, "rate": rate, "usual": .3, "n": 200}
    rows = [Fake([(900, "black_king_bar")] if i % 10 < (6 if i < 50 else 2) else [], hero=7, foes=[33 if i < 50 else 34]) for i in range(200)]
    got = own_answers(rows, [pair(33, .5), pair(34, .5), pair(7, .5), pair(99, .5)])
    assert [x["enemy"] for x in got] == [33, 99]  # not 34, whose games go the other way, and never the hero itself
    assert got[0]["own"] == .6 and got[0]["rest"] == .2 and "own" not in got[1]
    never = [Fake([], hero=7, foes=[33]) for _ in range(200)]
    assert own_answers(never, [pair(33, .1)]) == []  # what is never bought cannot be bought less


def test_other_boots_are_another_build_only_with_other_items():
    build = lambda boots, *more: [Fake([(300, boots), (900, "blink"), *more]) for _ in range(80)]
    made_of_them = build("power_treads") + build("phase_boots", (1500, "berserkers_sabatons"))
    assert second_build(made_of_them, "power_treads") is None
    other = build("power_treads") + build("phase_boots", (1500, "manta"))
    assert [x["id"] for x in second_build(other, "power_treads")["items"]] == ["manta"]


def test_full_slots_say_what_gets_sold():
    path = ["mask_of_madness", "echo_sabre", "blink", "black_king_bar", "lesser_crit", "greater_crit", "harpoon"]
    ids = {k: v["id"] for k, v in load()["items"].items()}
    end = [ids[k] for k in ("power_treads", "swift_blink", "black_king_bar", "greater_crit", "harpoon", "satanic")]
    build = lambda boots: [Fake([(200, boots)] + [(300 * n, k) for n, k in enumerate(path, 1)] + [(2300, "satanic")]) for _ in range(40)]
    rows = build("power_treads")
    for r in rows:
        r.p["end"], r.p["bag"] = end, []
    got = sold(rows, path, "power_treads")
    assert got == {"n": 40, "items": [{"id": "mask_of_madness", "share": 1}]}  # Swift Blink still counts as Blink
    others = build("phase_boots")
    for r in others:
        r.p["end"], r.p["bag"] = end[1:], []
    assert [x["id"] for x in sold(rows + others, path, "power_treads")["items"]] == ["mask_of_madness"]  # no Treads, none sold
    assert sold(rows, path[:4], "power_treads") is None  # a slot is free


def late(sets, minutes=52, extra=()):
    """One long game per inventory. Every game ends with exactly those items in the six slots."""
    ids = {k: v["id"] for k, v in load()["items"].items()}
    rows = []
    for s in sets:
        r = Fake([(300 * n, k) for n, k in enumerate((*s, *extra), 1)])
        r.g.dur, r.p["end"], r.p["bag"] = minutes * 60, [ids[k] for k in s], []
        rows.append(r)
    return rows


CORE = ("black_king_bar", "greater_crit", "harpoon", "satanic")


def test_final_build_is_a_real_inventory_in_its_most_common_form():
    swift, dagger, odd = (*CORE, "swift_blink", "power_treads"), (*CORE, "blink", "power_treads"), ("radiance", "heart", "manta", "skadi", "butterfly", "travel_boots")
    rows = late([swift] * 25 + [dagger] * 15 + [odd] * 10)
    for r in rows[:30]:
        r.buys.append((100, "mask_of_madness"))
    ids = {k: v["id"] for k, v in load()["items"].items()}
    rows[0].p["bag"] = [ids["mask_of_madness"]]
    got = final_build(rows, ["power_treads", "mask_of_madness", "basher"])
    slots = {x["id"]: x for x in got["slots"]}
    assert set(slots) == set(swift) and got["twins"] == 25 and got["n"] == 50 and got["after"] == 50
    assert slots["swift_blink"]["share"] == .5 and slots["swift_blink"]["forms"] == [{"id": "blink", "share": .3}]
    # named in the steps, but not here: only buyers count, and the backpack counts as kept
    assert got["gone"] == [{"id": "mask_of_madness", "bought": 30, "kept": 1}, {"id": "basher", "bought": 0, "kept": 0}]
    assert not {"blink", "swift_blink"} & {x["id"] for x in got["swaps"]} and all(x["for"] is None for x in got["swaps"])  # only 10 odd games


def test_final_build_prefers_the_finished_item_to_its_part():
    base = (*CORE, "power_treads")
    got = final_build(late([(*base, "kaya")] * 2 + [(*base, "kaya_and_sange")] * 28 + [(*base, "yasha_and_kaya")] * 12))
    assert "kaya_and_sange" in {x["id"] for x in got["slots"]}


def test_one_item_fills_one_slot():
    both, merged = frozenset({"phase_boots", "armlet", "blink"}), frozenset({"berserkers_sabatons", "swift_blink"})
    assert matched(both, merged) == {"armlet": "berserkers_sabatons", "blink": "swift_blink"}
    assert matched(merged, both) == {"berserkers_sabatons": "armlet", "swift_blink": "blink"}
    assert matched(both, both) == {k: k for k in both}


def test_final_build_is_as_big_as_the_usual_inventory():
    three, five, six = CORE[:3], (*CORE, "power_treads"), (*CORE, "power_treads", "manta")
    assert final_build(late([five] * 39)) == {"n": 0, "long": 39}
    assert final_build(late([five] * 60, minutes=30)) == {"n": 0, "long": 0}  # short games never fill the slots
    assert final_build(late([("blink",)] * 60)) == {"n": 0, "long": 60, "empty": True}
    got = final_build(late([five] * 40 + [three] * 25 + [six] * 10, minutes=41, extra=["aghanims_shard"]))
    assert got["size"] == 5 and got["n"] == 75 and got["after"] == 40
    assert got["used"] == [{"id": "aghanims_shard", "share": 1}]
    assert got["cost"] == sum(load()["items"][k]["cost"] for k in five)


def test_final_build_names_a_replacement_only_beyond_luck():
    base = (*CORE, "power_treads")
    either = final_build(late([(*base, "monkey_king_bar")] * 40 + [(*base, "butterfly")] * 30))
    assert either["swaps"] == [{"id": "butterfly", "share": .429, "for": "monkey_king_bar"}]
    few = final_build(late([(*base, "monkey_king_bar")] * 40 + [(*base, "butterfly")] * 9))
    assert few["swaps"] == [{"id": "butterfly", "share": .184, "for": None}]
    other = final_build(late([(*CORE, "manta", "monkey_king_bar")] * 40 + [(*CORE, "manta", "travel_boots")] * 30))
    assert other["swaps"] == [{"id": "travel_boots", "share": .429, "for": None, "boots": True}]  # boots replace only boots


def test_a_move_during_the_patch_changes_the_common_pick():
    n, day = 600, 86400
    e = Engine.__new__(Engine)
    e.start, e.last, e.trend = {i: i * 28 * day // n for i in range(n)}, 28 * day, {}
    lab = ["a" if i < 450 or i % 5 == 0 else "b" for i in range(n)]
    d = Decision(("max1", 1, 1), "max1", lab, np.zeros(n), np.full(n, .5), list(range(n)), match=np.arange(n))
    e._watch_trend(d)
    assert e.trend[d.key]["lead"] == "b"
    trend, e = e.trend, bare([d])
    e.trend = trend
    assert e.recommend(d.key)["pick"] == "b" and e.recommend(d.key)["common"] == "b"
    steady = Decision(d.key, "max1", ["a", "a", "b"] * 200, d.resid, d.chance, d.player, match=d.match)
    e.start, e.last, e.trend = {i: i * 28 * day // n for i in range(n)}, 28 * day, {}
    e._watch_trend(steady)
    assert not e.trend
    close = Decision(d.key, "max1", ["a" if i < 450 or i % 2 else "b" for i in range(n)], d.resid, d.chance, d.player, match=d.match)
    e._watch_trend(close)
    assert e.trend[d.key]["moved"] in "ab" and e.trend[d.key]["lead"] == "a"  # an even last week changes nothing
    # b rises and passes a, the old favourite, but only just leads c: too close to call
    three = Decision(d.key, "max1", [("a", "a", "c")[i % 3] if i < 450 else "bbbbbbbccccccaa"[i % 15] for i in range(n)],
                     d.resid, d.chance, d.player, match=d.match)
    e._watch_trend(three)
    assert max(e.trend[d.key]["recent"], key=e.trend[d.key]["recent"].get) == "b" and e.trend[d.key]["lead"] == "a"


def test_a_clear_loser_is_named_even_when_the_pick_is_neither():
    r = judged({"a": 1500, "b": 1000, "c": 900}, key=("talent", 1, 1), gain={"b": .12, "c": -.12, "a": .06})
    assert ("b", "c") in r["beats"] and ("c", "b") not in r["beats"]


def test_a_talent_is_judged_with_the_heros_other_positions():
    """Good in one position by luck and flat in the two others: no reason to overrule."""
    lucky = [choice({"a": 90, "b": 60}, key=("talent", 1, p, 1), seed=p) for p in (1, 2, 3)]
    b = np.array([l == "b" for l in lucky[0].label])
    for d in lucky[1:]:
        d.resid[:] = np.arange(150) % 2 - .5
    lucky[0].resid[:] = np.where(b, np.arange(150) % 4 > 0, np.arange(150) % 2 > 0) - .5
    f = lambda ds: fit_family(ds, np.eye(len(TAUS))[4])[0][0]
    better = lambda fit: fit.prob_above(fit.pair(fit.labels.index("b"), fit.labels.index("a")))
    assert better(f(lucky[:1])) > better(f(lucky)) + .02
    start = [Decision(("start", *d.key[1:]), "start", d.label, d.resid, d.chance, d.player, match=d.match) for d in lucky]
    assert better(f(start[:1])) == pytest.approx(better(f(start)))  # other kinds stay apart


def test_points_in_attributes_are_part_of_the_order():
    a, b, c = load()["heroes"]["18"]["abilities"][:3]
    rows = [Fake([], hero=18, skills=[a, b, a, 730, a, a, 999999]) for _ in range(40)]
    assert [s["id"] for s in ability_table(rows, None, None)["steps"]] == [a, b, a, 730, a, a]


def test_no_much_better_option_needs_both_scorings():
    n = 6000
    key, lab = ("item", 1, 1, 1), ["a", "b"] * (n // 2)
    flat, up = np.tile([.5, .5, -.5, -.5], n // 4), np.tile([.5, .5, -.5, .5], n // 4)
    make = lambda k, res: Decision((k, *key[1:]), k, lab, res * 1.0, np.full(n, .5), list(range(n)), match=np.arange(n))
    a, b = make("item", flat), make("item_done", up)
    e = bare([a]); two = bare([b])
    e.fits |= two.fits; e.at |= two.at; e.decisions |= two.decisions
    r = e.recommend(key)
    assert r["pick"] == "a" and r["reason"] == "unclear"  # the finish score says b is far better
