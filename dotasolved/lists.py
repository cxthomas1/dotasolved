"""What players do, without a verdict: items that usually come next, small items, support spending, answers
to enemy heroes. These lists fill in where the decisions have too few games. They never claim to be better."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from . import config
from .constants import BOOTS, EXTRAS, item_class, load
from .games import Row, ability_points, first_boots, first_maxed, maxed

HELD = 600                 # a big item counts as part of the build if it was used this long before an upgrade
LATER_FLOOR = 0.12
MIN_LATE = 50              # games of 35 minutes needed for a list of later items
ROLES = {1: "core", 2: "core", 3: "core", 4: "support", 5: "support"}
ANSWER_BY = 1800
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
    items, big = load()["items"], _first(r, lambda k: item_class().get(k) == "major")
    return {k: t for k, t in big.items()
            if not any(k in items[k2]["parts"] and 0 <= t2 - t < HELD for k2, t2 in big.items() if k2 != k)}


def owned(rows: list[Row], item: str, at=2100) -> dict | None:
    """Share of the long games in which the item was bought by minute 35."""
    late = [r for r in rows if r.g.dur >= at]
    n = sum(any(k == item and t <= at for t, k in r.buys) for r in late)
    return {"n": len(late), "share": round(n / len(late), 3)} if len(late) >= MIN_LATE else None


def later_items(rows: list[Row], path: set, boots: str | None) -> dict:
    """Big items that are not a step of the build, by the time they are usually finished."""
    same = [r for r in rows if (b := first_boots(r)) and b[1] == boots]
    if sum(r.g.dur >= 2100 for r in same) >= 100:
        rows = same  # other boots often mean another build
    else:
        boots = None
    late, mid = ([r for r in rows if r.g.dur >= t] for t in (2100, 1500))
    if len(late) < MIN_LATE:
        return {"n": len(late), "items": [], "boots": None}
    got = defaultdict(list)
    for r in late:
        for k, t in _held(r).items():
            if t <= 2100 and k not in path and k != "aghanims_shard":
                got[k].append(t)
    early = Counter(k for r in mid for k, t in _held(r).items() if t <= 1500)
    out = [{"id": k, "n": len(ts), "by35": round(len(ts) / len(late), 3), "by25": round(early[k] / len(mid), 3), **minutes(ts)}
           for k, ts in got.items() if len(ts) >= max(LATER_FLOOR * len(late), 5)]
    return {"n": len(late), "boots": boots, "items": sorted(out, key=lambda x: x["med"])}


def shard(rows: list[Row]) -> dict | None:
    late = [r for r in rows if r.g.dur >= 1800]
    ts = [t for r in late if (t := _first(r, lambda k: k == "aghanims_shard").get("aghanims_shard")) is not None]
    return {"n": len(late), "share": round(len(ts) / len(late), 3), **minutes(ts)} if len(late) >= MIN_LATE and len(ts) >= 10 else None


def small_items(rows: list[Row], by=900, floor=0.15) -> list[dict]:
    """Finished small items bought by minute 15, with the usual number of copies and what they turn into."""
    items, cls = load()["items"], item_class()
    rows = [r for r in rows if r.g.dur >= by]
    when, copies, into = defaultdict(list), defaultdict(list), defaultdict(Counter)
    for r in rows:
        for k, t in _first(r, lambda k: cls.get(k) == "early" and k not in BOOTS, by).items():
            when[k].append(t); copies[k].append(sum(k2 == k and t2 <= by for t2, k2 in r.buys))
            for k2 in {k2 for t2, k2 in r.buys if t2 >= t and k in items[k2]["parts"]}:
                into[k][k2] += 1
    out = []
    for k, ts in sorted(when.items(), key=lambda x: np.median(x[1])):
        if len(ts) >= max(floor * len(rows), config.MIN_OPTION):
            up = into[k].most_common(1)
            out.append({"id": k, "n": len(ts), "share": round(len(ts) / len(rows), 3), "copies": int(np.median(copies[k])),
                        "into": up[0][0] if up and up[0][1] >= len(ts) / 2 else None, **minutes(ts)})
    return out


def support_spending(rows: list[Row], by=900) -> dict | None:
    rows = [r for r in rows if r.g.dur >= by]
    if len(rows) < MIN_LATE:
        return None
    n = lambda k: [sum(k2 == k and t <= by for t, k2 in r.buys) for r in rows]
    return {"n": len(rows), "observer": round(float(np.mean(n("ward_observer"))), 1), "sentry": round(float(np.mean(n("ward_sentry"))), 1),
            "smoke": round(float(np.mean(np.array(n("smoke_of_deceit")) > 0)), 3), "dust": round(float(np.mean(np.array(n("dust")) > 0)), 3)}


def no_boots(rows: list[Row]) -> dict:
    late = [r for r in rows if r.g.dur >= 1800]
    return {"n": len(late), "never": sum(first_boots(r) is None for r in late)}


def second_build(rows: list[Row], boots: str | None) -> dict | None:
    """Another pair of boots that many players take and that leads to clearly different items."""
    by = defaultdict(list)
    for r in rows:
        if b := first_boots(r):
            by[b[1]].append(r)
    total = sum(map(len, by.values()))
    for other, rs in sorted(by.items(), key=lambda x: -len(x[1])):
        if other == boots or boots not in by or len(rs) < max(100, 0.2 * total):
            continue
        share = lambda games: (lambda late: {k: n / len(late) for k, n in Counter(k for r in late for k, t in _held(r).items() if t <= 2100).items()}
                               if late else {})([r for r in games if r.g.dur >= 2100])
        mine, base = share(rs), share(by[boots])
        items = [{"id": k, "share": round(v, 3), "usual": round(base.get(k, 0), 3)} for k, v in mine.items() if v - base.get(k, 0) >= 0.3]
        if items:
            return {"boots": other, "n": len(rs), "share": round(len(rs) / total, 3), "items": sorted(items, key=lambda x: -x["share"])}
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
            if got[s["id"]] == 4:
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


def by_state(d, labels) -> list[dict]:
    """Options that players take much more often when ahead, or when behind, at the moment of choice."""
    lab, ahead = np.array([str(l) for l in d.label]), d.chance >= 0.5
    a, b, out = ahead.sum(), (~ahead).sum(), []
    if min(a, b) < 50:
        return out
    for l in labels:
        y = lab == str(l)
        pa, pb, p = y[ahead].mean(), y[~ahead].mean(), y.mean()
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
    """The role's answers that this hero really uses, with the hero's own numbers where there are enough.
    An item that most games have anyway is no answer to anyone."""
    out = []
    has = [set(_first(r, lambda k: True, ANSWER_BY)) for r in rows]
    foes = [{p["h"] for p in r.g.rec["players"] if p["rad"] != r.p["rad"]} for r in rows]
    for x in pairs:
        buys = np.array([x["item"] in s for s in has])
        against = np.array([x["enemy"] in f for f in foes])
        if 0.03 <= buys.mean() <= 0.6 or (buys.mean() < 0.03 and against.sum() >= 10 and buys[against].mean() >= 0.15):
            out.append(x | ({"own_n": int(against.sum()), "own": round(float(buys[against].mean()), 3)} if against.sum() >= 20 else {}))
    return out[:12]
