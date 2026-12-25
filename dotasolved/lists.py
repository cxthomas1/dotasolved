"""What players do, without a verdict: items that usually come next, small items, support spending, answers
to enemy heroes. These lists fill in where the decisions have too few games. They never claim to be better."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import config
from .constants import BOOTS, EXTRAS, item_class, load
from .games import ATTRIBUTES, Row, ability_points, first_boots, first_maxed, maxed

HELD = 600                 # a big item counts as part of the build if it was used this long before an upgrade
LATER_FLOOR = 0.12
SLOTS = 6
LONG = 2100                # later items are counted in games of 35 minutes or more
FINAL_AFTER = (3000, 2700, 2400, LONG)  # a final build comes from the longest games that are enough
ENOUGH_FINAL = 40          # that many of them
BLINKS = {"blink", "arcane_blink", "overwhelming_blink", "swift_blink"}
ENOUGH_LATE = 60           # that many of them, or the list looks at games that share fewer steps
BIG_LEAD = 3.0             # thousand gold
ROLES = {1: "core", 2: "core", 3: "core", 4: "support", 5: "support"}
ANSWER_BY = 1800
OWN_GAMES = 20             # against one enemy, to show the hero's own numbers
ANSWERS_BESIDE = {"dust", "monkey_king_bar"}


def minutes(ts) -> dict:
    q = np.percentile(np.array(ts) / 60, [25, 50, 75])
    return {"q1": round(float(q[0]), 1), "med": round(float(q[1]), 1), "q3": round(float(q[2]), 1)}


def _first(r: Row, wanted, by=None) -> dict[str, int]:
    out = {}
    for t, k in r.buys:
        if wanted(k) and k not in out and (by is None or t <= by):
            out[k] = t
    return out


def _held(r: Row) -> dict[str, int]:
    """Big items and when they were finished, without parts that were upgraded soon after."""
    items, big = load()["items"], _first(r, lambda k: item_class().get(k) == "major" and k != "aghanims_shard")
    return {k: t for k, t in big.items()
            if not any(k in items[k2]["parts"] and 0 <= t2 - t < HELD for k2, t2 in big.items() if k2 != k)}


def follows(rows: list[Row], path: list[str]) -> tuple[list[Row], int]:
    """Games that share the build, as many steps of it as still leave enough long games. What the others
    buy later belongs to another build."""
    for steps in range(len(path), 0, -1):
        same = [r for r in rows if {k for _, k in r.majors[:steps]} == set(path[:steps])]
        if sum(r.g.dur >= LONG for r in same) >= ENOUGH_LATE:
            return same, steps
    return rows, 0


def owned(rows: list[Row], item: str) -> dict | None:
    """Share of the long games in which the item was bought by minute 35."""
    late = [r for r in rows if r.g.dur >= LONG]
    n = sum(any(k == item and t <= LONG for t, k in r.buys) for r in late)
    return {"n": len(late), "share": round(n / len(late), 3)} if len(late) >= config.MIN_PICKS else None


def later_items(rows: list[Row], path: list[str], boots: str | None = None) -> dict:
    """Big items beside the steps of the build, by the time they are usually finished. All shares come from the
    same games, those that reached minute 35, so they can only grow with time."""
    late = [r for r in rows if r.g.dur >= LONG]
    if len(late) < config.MIN_PICKS:
        return {"n": len(late), "items": []}
    got = defaultdict(list)
    for r in late:
        for k, t in _held(r).items():
            if k not in path:
                got[k].append(t)
    by = lambda ts, at: round(sum(t <= at for t in ts) / len(late), 3)
    out = [{"id": k, "n": len(ts), "by25": by(ts, 1500), "by35": by(ts, LONG), "end": by(ts, 1e9), **minutes(ts)}
           for k, ts in got.items() if len(ts) >= max(LATER_FLOOR * len(late), 5)]
    for x in out:  # built from boots that this build does not have
        x["needs"] = next((k for k in load()["items"][x["id"]]["parts"] if k in BOOTS and k != boots), None)
    return {"n": len(late), "items": sorted(out, key=lambda x: x["med"])[:14]}


def sold(rows: list[Row], path: list[str], boots: str | None) -> dict | None:
    """Once boots and big items fill all six slots, the next new item replaces one. Which one is gone at the
    end of the long games that bought another?"""
    items = load()["items"]
    names = {v["id"]: k for k, v in items.items()}
    held = [k for k in path if not any(k in items[k2]["parts"] for k2 in path)]
    if not boots or len(held) + 1 < SLOTS:
        return None
    more = [r for r in rows if r.g.dur >= LONG and set(held) <= {k for _, k in r.majors}
            and any(k not in path and not any(p in held for p in items[k]["parts"]) for _, k in r.majors)]
    if len(more) < config.MIN_PICKS:
        return None
    # An upgrade still holds the item it was built from.
    left = [{x for k in r.p["end"] + r.p["bag"] if k in names for x in (names[k], *items[names[k]]["parts"])} for r in more]
    out = []
    for k in [boots, *held]:
        had = [s for r, s in zip(more, left) if any(k == x for _, x in r.buys)]  # some take other boots or none
        if len(had) >= config.MIN_PICKS:
            out.append({"id": k, "share": round(sum(k not in s for s in had) / len(had), 3)})
    return {"n": len(more), "items": sorted((x for x in out if x["share"] >= 0.25), key=lambda x: -x["share"])[:3]}


@lru_cache
def built_from(item: str) -> frozenset:
    """All items that went into this one, at any depth."""
    parts = load()["items"].get(item, {}).get("parts", [])
    return frozenset(parts).union(*(built_from(p) for p in parts))


def same_slot(a: str, b: str) -> bool:
    """An item and its upgrade fill the same slot of a build, and so do the three upgrades of Blink Dagger."""
    return a == b or a in built_from(b) or b in built_from(a) or {a, b} <= BLINKS


def matched(build: frozenset, held: frozenset) -> dict[str, str]:
    """Which held item fills each slot of the build. A held item fills one slot at most, so boots and an
    Armlet that became one item count once."""
    out, left = {k: k for k in build & held}, sorted(held - build)
    for k in sorted(build - held):
        if x := next((x for x in left if same_slot(k, x)), None):
            out[k] = x
            left.remove(x)
    return out


def final_build(rows: list[Row], steps: list[str] = ()) -> dict:
    """What the six slots look like late in the game.

    Looks at the longest games that are enough. The build is as big as the usual inventory there: at least
    half of the games hold that many big items or boots. Of the real inventories of that size it takes the
    one with most in common with all the others. An upgrade or a part of an item counts half. So it is an
    inventory that a real game ended with, and not a mix of items that nobody has held together. It shows
    what players end with. It says nothing about what wins: a long game is won or lost for many reasons, and
    there are too few of them to compare whole inventories. `steps` are the items that the page names before."""
    items, cls = load()["items"], item_class()
    names = {v["id"]: k for k, v in items.items()}
    big = lambda k: cls.get(k) == "major" or k in BOOTS
    have = lambda ids: frozenset(k for i in ids if (k := names.get(i)) and big(k))
    after = next((t for t in FINAL_AFTER if sum(r.g.dur >= t for r in rows) >= ENOUGH_FINAL), None)
    if not after:
        return {"n": 0, "long": sum(r.g.dur >= LONG for r in rows)}
    games = [(r, have(r.p["end"])) for r in rows if r.g.dur >= after]
    n, sets = len(games), [s for _, s in games]
    size = max(k for k in range(SLOTS + 1) if sum(len(s) >= k for s in sets) >= n / 2)
    if size < 2:
        return {"n": 0, "long": n, "empty": True}
    exact = Counter(k for s in sets for k in s)
    shoes = lambda k: k in BOOTS or bool(built_from(k) & BOOTS)
    common = lambda s: sum(1 if k == x else 0.5 for t in sets for k, x in matched(s, t).items())
    best = max(sorted((s for s in set(sets) if len(s) == size), key=sorted), key=common)
    fill = [matched(best, s) for s in sets]
    slots = []
    for k in sorted(best, key=lambda k: (-exact[k], k)):
        forms = Counter(f[k] for f in fill if f.get(k, k) != k)
        slots.append({"id": k, "share": round(exact[k] / n, 3), "forms": [{"id": x, "share": round(m / n, 3)} for x, m in forms.most_common(2) if m >= 0.1 * n]})
    gone = []
    for k in dict.fromkeys(steps):
        if not any(same_slot(k, x) for x in best):
            kept = [any(k == x or k in built_from(x) for x in have(r.p["end"] + r.p["bag"])) for r, _ in games if any(x == k for _, x in r.buys)]
            gone.append({"id": k, "bought": len(kept), "kept": sum(kept)})
    swaps = []
    for k, m in exact.most_common():
        if m < 0.15 * n or any(k == g["id"] for g in gone) or any(same_slot(k, x) for x in best):
            continue
        # In place of what? Something that most of these games lack, and lack more often than luck would explain.
        w, gap = np.array([k in s for s in sets]), {}
        if min(w.sum(), (~w).sum()) >= 15:
            for x in best:
                has = np.array([x in f for f in fill])
                p, there = has.mean(), has[w].mean()
                if there < 0.5 and shoes(k) == shoes(x):
                    gap[x] = (has[~w].mean() - there) / np.sqrt(max(p * (1 - p), 0.02) * (1 / w.sum() + 1 / (~w).sum()))
        out = max(sorted(gap), key=gap.get, default=None)
        swaps.append({"id": k, "share": round(m / n, 3), "for": out if out and gap[out] >= 3 else None} | ({"boots": True} if shoes(k) else {}))
    used = [(k, sum(any(x == k for _, x in r.buys) for r, _ in games)) for k in ("aghanims_shard", "ultimate_scepter_2", "moon_shard")]
    last = [max(ts) for r, s in games if (ts := [t for t, k in r.buys if k in s])]
    return {"n": n, "after": after // 60, "size": size, "twins": sum(s == best for s in sets), "cost": sum(items[k]["cost"] for k in best),
            "slots": slots, "swaps": swaps[:6], "gone": gone, "used": [{"id": k, "share": round(m / n, 3)} for k, m in used if m >= 0.1 * n],
            "last": minutes(last) if last else None}


def next_item(rows: list[Row]) -> dict | None:
    """The second big item, in games that got that far."""
    two = [r.majors[1][1] for r in rows if len(r.majors) > 1]
    if len(two) < config.MIN_PICKS:
        return None
    return {"n": len(two), "items": [{"id": k, "share": round(n / len(two), 3)} for k, n in Counter(two).most_common(3) if n >= 0.1 * len(two)]}


def shard(rows: list[Row]) -> dict | None:
    late = [r for r in rows if r.g.dur >= 1800]
    ts = [t for r in late if (t := _first(r, lambda k: k == "aghanims_shard").get("aghanims_shard")) is not None]
    return {"n": len(late), "share": round(len(ts) / len(late), 3), **minutes(ts)} if len(late) >= config.MIN_PICKS and len(ts) >= 10 else None


def small_items(rows: list[Row], by=900, floor=0.15) -> list[dict]:
    """Finished small items bought by minute 15, how many players buy a second one, and what they turn into."""
    items, cls = load()["items"], item_class()
    rows = [r for r in rows if r.g.dur >= by]
    when, twice, into = defaultdict(list), defaultdict(list), defaultdict(Counter)
    for r in rows:
        for k, t in _first(r, lambda k: cls.get(k) == "early" and k not in BOOTS, by).items():
            when[k].append(t); twice[k] += sorted(t2 for t2, k2 in r.buys if k2 == k and t2 <= by)[1:2]
            for k2 in {k2 for t2, k2 in r.buys if t2 >= t and k in items[k2]["parts"]}:
                into[k][k2] += 1
    out = []
    for k, ts in sorted(when.items(), key=lambda x: np.median(x[1])):
        if len(ts) >= max(floor * len(rows), config.MIN_OPTION):
            up = into[k].most_common(1)
            out.append({"id": k, "n": len(ts), "share": round(len(ts) / len(rows), 3), 
                        "second": {"share": round(len(twice[k]) / len(rows), 3), "med": minutes(twice[k])["med"]} if len(twice[k]) >= 0.25 * len(rows) else None,
                        "into": up[0][0] if up and up[0][1] >= len(ts) / 2 else None, **minutes(ts)})
    return out


def support_spending(rows: list[Row], by=900) -> dict | None:
    rows = [r for r in rows if r.g.dur >= by]
    if len(rows) < config.MIN_PICKS:
        return None
    n = lambda k: [sum(k2 == k and t <= by for t, k2 in r.buys) for r in rows]
    return {"n": len(rows), "observer": round(float(np.mean(n("ward_observer"))), 1), "sentry": round(float(np.mean(n("ward_sentry"))), 1),
            "smoke": round(float(np.mean(np.array(n("smoke_of_deceit")) > 0)), 3), "dust": round(float(np.mean(np.array(n("dust")) > 0)), 3)}


def no_boots(rows: list[Row]) -> dict:
    late = [r for r in rows if r.g.dur >= 1800]
    return {"n": len(late), "never": sum(first_boots(r) is None for r in late)}


def second_build(rows: list[Row], boots: str | None) -> dict | None:
    """Other boots, or none, that many players take and that go with clearly different items."""
    by = defaultdict(list)
    for r in rows:
        if r.g.dur >= LONG:
            b = first_boots(r)
            by[b[1] if b else "none"].append(r)
    total = sum(map(len, by.values()))
    share = lambda games: {k: n / len(games) for k, n in Counter(k for r in games for k, t in _held(r).items() if t <= LONG).items()}
    for other, rs in sorted(by.items(), key=lambda x: -len(x[1])):
        if other == boots or boots not in by or len(rs) < max(ENOUGH_LATE, 0.15 * total):
            continue
        mine, base = share(rs), share(by[boots])
        items = [{"id": k, "share": round(mine.get(k, 0), 3), "usual": round(base.get(k, 0), 3)} for k in {*mine, *base}
                 if abs(mine.get(k, 0) - base.get(k, 0)) >= 0.2
                 and not BOOTS & set(load()["items"][k]["parts"])]  # made from the boots, so no choice of its own
        if items:
            return {"boots": other, "n": len(rs), "share": round(len(rs) / total, 3),
                    "items": sorted(items, key=lambda x: x["usual"] - x["share"])[:6]}
    return None


def ability_table(rows: list[Row], first, second) -> dict:
    """The most common next point given the points already spent, so every step is a real, playable state.
    If that drifts away from the most common second ability to max, only games that maxed it are used."""
    games = [r for r in rows if first is None or (first_maxed(r) or [None])[0] == first]

    def walk(seqs):
        path, steps = Counter(), []
        for k in range(18):
            nxt = Counter(s[k] for s in seqs if len(s) > k and Counter(s[:k]) == path)
            n = sum(nxt.values())
            if n < config.MIN_OPTION * 2:
                break
            (a, m), *rest = nxt.most_common(2)
            steps.append({"id": a, "n": n, "share": round(m / n, 3)})
            if m / n < 0.6 and rest:
                steps[-1] |= {"or": rest[0][0], "or_share": round(rest[0][1] / n, 3)}
            path[a] += 1
        return steps

    def done(steps):
        got, out = Counter(), []
        for s in steps:
            got[s["id"]] += 1
            if got[s["id"]] == 4 and s["id"] != ATTRIBUTES:
                out.append(s["id"])
        return out
    steps = walk([ability_points(r) for r in games])
    if second is not None and len(done(steps)) > 1 and done(steps)[1] != second:
        games = [r for r in games if len(m := maxed(r)) > 1 and m[1][0] == second]
        steps = walk([ability_points(r) for r in games])
    # Most heroes get no ability point at levels 15 to 17, so point 15 comes at level 18.
    late = [len(ability_points(r)) for r in rows if 15 <= r.p["lvl"] <= 17]
    return {"steps": steps, "n": len(games), "first": first,
            "point15": 18 if len(late) >= 10 and np.mean(np.array(late) == 14) >= 0.5 else None}


def by_state(d, lead, labels) -> list[dict]:
    """Options that players take much more often when their team is far ahead in gold, or far behind, at the
    moment of choice."""
    lab, ahead, behind, out = np.array([str(l) for l in d.label]), lead >= BIG_LEAD, lead <= -BIG_LEAD, []
    a, b = ahead.sum(), behind.sum()
    if min(a, b) < 40:
        return out
    for l in labels:
        y = lab == str(l)
        pa, pb, p = y[ahead].mean(), y[behind].mean(), y[ahead | behind].mean()
        if abs(pa - pb) >= 0.12 and abs(pa - pb) >= 3 * np.sqrt(p * (1 - p) * (1 / a + 1 / b)):
            out.append({"id": l, "ahead": round(float(pa), 3), "behind": round(float(pb), 3)})
    return out


def answers(all_rows: dict) -> dict:
    """Items bought much more or less often against one enemy hero, pooled over all heroes in the role.

    The expected rate is each hero's own rate in that position, so this is not about who buys the item.
    Shuffling the enemies gives almost no pair that passes these bars."""
    cls, out = item_class(), {}
    want = lambda k: cls.get(k) == "major" or k in ANSWERS_BESIDE
    for role in ("core", "support"):
        keys = [k for k, rs in all_rows.items() if ROLES[k[1]] == role and len(rs) >= 20]
        rows = [r for k in keys for r in all_rows[k]]
        if len(rows) < 1000:
            out[role] = []
            continue
        has = [set(_first(r, want, ANSWER_BY)) for r in rows]
        items = sorted({k for s in has for k in s})
        at = {k: j for j, k in enumerate(items)}
        heroes = sorted({p["h"] for r in rows for p in r.g.rec["players"]})
        col = {h: j for j, h in enumerate(heroes)}
        Y, E = np.zeros((len(rows), len(items)), np.float32), np.zeros((len(rows), len(heroes)), np.float32)
        group = np.zeros(len(rows), int)
        number = {k: j for j, k in enumerate(keys)}
        for i, r in enumerate(rows):
            Y[i, [at[k] for k in has[i]]] = 1
            E[i, [col[p["h"]] for p in r.g.rec["players"] if p["rad"] != r.p["rad"]]] = 1
            group[i] = number[(r.hero, r.pos)]
        rate = np.stack([Y[group == j].mean(0) for j in range(len(keys))])
        X = rate[group]
        n, seen, expect, var = E.sum(0)[:, None], E.T @ Y, E.T @ X, E.T @ (X * (1 - X))
        z, gap = (seen - expect) / np.sqrt(np.maximum(var, 1e-9)), (seen - expect) / np.maximum(n, 1)
        ok = (n >= 60) & (expect >= 3) & (np.abs(z) >= 4) & (np.abs(gap) >= 0.05)
        out[role] = sorted(({"enemy": heroes[a], "item": items[b], "n": int(n[a, 0]), "rate": round(float(seen[a, b] / n[a, 0]), 3),
                             "usual": round(float(expect[a, b] / n[a, 0]), 3)} for a, b in np.argwhere(ok)),
                           key=lambda x: -abs(x["rate"] - x["usual"]))
    return out


def own_answers(rows: list[Row], pairs: list[dict]) -> list[dict]:
    """The role's answers that fit this hero, with the hero's own numbers against that enemy and against
    everyone else where there are enough games. If those show no difference, the answer is not this hero's."""
    out = []
    has = [set(_first(r, lambda k: True, ANSWER_BY)) for r in rows]
    foes = [{p["h"] for p in r.g.rec["players"] if p["rad"] != r.p["rad"]} for r in rows]
    for x in pairs:
        if x["enemy"] == rows[0].hero:
            continue
        buys, against = np.array([x["item"] in s for s in has]), np.array([x["enemy"] in f for f in foes])
        n, more, usual = int(against.sum()), x["rate"] > x["usual"], buys.mean()
        own, rest = (float(buys[against].mean()) if n else 0.0), (float(buys[~against].mean()) if n < len(rows) else 0.0)
        # An item that most games have anyway is no answer, and one the hero never buys cannot be bought less.
        if not (0.03 if more else 0.1) <= usual <= 0.6 and not (more and usual < 0.03 and n >= 10 and own >= 0.15):
            continue
        if n >= OWN_GAMES and (own - rest if more else rest - own) < 0.02:
            continue
        if x["item"] == "dust" and not more:
            continue  # less Dust only means that nobody hides
        out.append(x | ({"own_n": n, "own": round(own, 3), "rest": round(rest, 3)} if n >= OWN_GAMES else {}))
    # Dust has one obvious use against many heroes, so it must not crowd out the rest.
    return [x for x in out if x["item"] != "dust"][:12] + [x for x in out if x["item"] == "dust"][:12]
