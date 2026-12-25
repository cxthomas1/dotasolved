"""Collect the verdicts into plain data for the page, plus the checks shown beside them."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from . import config
from .builds import KEEP, OTHER, TIER_FROM, Engine, ability_points, first_maxed, used_up
from .constants import BOOTS, item_class, load
from .shrink import fit_family


def minutes(ts) -> dict:
    q = np.percentile(np.array(ts) / 60, [25, 50, 75])
    return {"q1": round(float(q[0]), 1), "med": round(float(q[1]), 1), "q3": round(float(q[2]), 1)}


def slim(rec: dict) -> dict:
    """Round, and cut long lists of options, but never the pick itself."""
    out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "options"}
    if "options" in rec:
        out["options"] = [{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in o.items()} for n, o in enumerate(rec["options"])
                          if n < 8 or o["id"] in (rec["pick"], rec["common"], KEEP)]
    return out


def inclusion(rows, wanted, before=None, floor=0.15):
    """How often each item is bought, among games that lasted until `before` (all games without it).
    Parts that went into a bigger item later are left out."""
    rows = [r for r in rows if before is None or r.g.dur >= before]
    got = {}
    for r in rows:
        first, gone = {}, used_up(r.buys)
        for t, k in r.buys:
            if (before is None or t <= before) and wanted(k) and k not in gone and k not in first:
                first[k] = t
        for k, t in first.items():
            got.setdefault(k, []).append(t)
    n = max(len(rows), 1)
    return [{"id": k, "n": len(ts), "share": round(len(ts) / n, 3), **minutes(ts)}
            for k, ts in sorted(got.items(), key=lambda x: -len(x[1])) if len(ts) / n >= floor and len(ts) >= config.MIN_OPTION]


def skill_order(rows, first_max) -> dict:
    """The most common next point given the points already spent, so every step is a real, playable state."""
    seqs = [ability_points(r) for r in rows if first_max is None or (first_maxed(r) or [None])[0] == first_max]
    path, steps = Counter(), []
    for k in range(18):
        nxt = Counter(s[k] for s in seqs if len(s) > k and Counter(s[:k]) == path)
        n = sum(nxt.values())
        if n < config.MIN_OPTION * 2:
            break
        a, m = nxt.most_common(1)[0]
        steps.append({"id": a, "n": n, "share": round(m / n, 3)})
        path[a] += 1
    return {"steps": steps, "n": len(seqs), "first": first_max}


def hero_position(e: Engine, key, path) -> dict:
    h, pos = key
    rows = e.rows[key]
    cls = item_class()
    slots = []
    for info, rec in e.slot_info[key]:
        s = slim(rec) | {k: info[k] for k in ("reached", "finished", "guessed")}
        if rec["status"] == "ok":
            s["when"] = minutes([t for _, o, t in info["picks"] if o == rec["pick"]])
        slots.append(s)
    core = {p for p in path if p}
    late = [r for r in rows if r.g.dur >= 1800]
    other = inclusion(late, lambda k: cls.get(k) == "major" and k not in core, floor=0.08)[:10]
    m1 = e.recommend(("max1", h, pos))
    boots = slim(e.recommend(("boots", h, pos)))
    if boots["status"] == "ok":
        boots["when"] = minutes([t for r in rows for t, k in r.buys if k == boots["pick"]])
    return {
        "games": len(rows), "wins": int(sum(r.win for r in rows)), "players": len({r.who for r in rows}),
        "start": start_data(e, key, rows),
        "early": inclusion(rows, lambda k: cls.get(k) == "early" and k not in BOOTS, 900),
        "boots": boots,
        "slots": slots, "other": other, "other_n": len(late),
        "max1": slim(m1), "skills": skill_order(rows, m1.get("pick") if m1["status"] == "ok" else None),
        "talents": [slim(e.recommend(("talent", h, pos, t))) for t in (1, 2, 3, 4)],
        "neutrals": [{"tier": t, "artifact": slim(e.recommend(("artifact", h, pos, t))),
                      "enchant": slim(e.recommend(("enchant", h, pos, t)))} for t in TIER_FROM],
    }


def start_data(e: Engine, key, rows) -> dict:
    """The verdict on the common core, its items, and what players who have it add with the other gold."""
    core, items = e.core.get(key, Counter()), load()["items"]
    with_core = [s for r in rows if (s := Counter(e.start_items(r) or ())) and s >= core]
    extra = Counter(k for s in with_core for k in s - core)
    return slim(e.recommend(("start", *key))) | {
        "core": sorted(core.elements()), "cost": sum(items[k]["cost"] * n for k, n in core.items()),
        "added": [{"id": k, "n": v, "share": round(v / len(with_core), 3)} for k, v in extra.most_common(8)
                  if v / len(with_core) >= 0.10 and v >= 5]}


def placebo(e: Engine, rounds=5, seed=7) -> dict:
    """Shuffle who picked what inside every decision and grade again. Real edges vanish, so whatever is
    still called high confidence is a false alarm. How much options can differ stays as learned from the
    real picks; relearning it from shuffled ones would shrink everything to zero and flatter the method."""
    rng = np.random.default_rng(seed)
    out = {"decisions": 0, "high": 0, "switched": 0, "rounds": rounds}
    real = dict(e.fits)
    second = {(e.SECOND[d.key[0]], *d.key[1:]): d for ds in e.decisions.values() for d in ds if d.key[0] in e.SECOND}
    done = {d.key: d for ds in e.decisions.values() for d in ds if d.key in second}
    for _ in range(rounds):
        for fam, ds in e.decisions.items():
            if fam.split("_")[-1].startswith("done") or not ds:
                continue
            fake = [replace(d, label=[d.label[i] for i in rng.permutation(len(d.label))]) for d in ds]
            for d, f in zip(fake, fit_family(fake, e.weights[fam])[0]):
                e.fits[d.key] = f
                key2 = (e.SECOND.get(d.key[0]), *d.key[1:])
                if key2 in done:  # the same shuffled picks, scored at the finish
                    new, d2 = dict(zip(d.match, d.label)), done[key2]
                    d2 = replace(d2, label=[new[m] for m in d2.match])
                    e.fits[key2] = fit_family([d2], e.weights[d2.family])[0][0]
                r = e.recommend(d.key)
                if r["status"] == "ok":
                    out["decisions"] += 1; out["high"] += r["grade"] == "high"; out["switched"] += r["switched"]
    e.fits = real
    return out


def replicate(e: Engine) -> dict:
    """Find the best-looking option at each decision in half the matches, then look at it in the other half.

    If the method is honest, the gain it promises is about the gain that shows up in matches it did not use.
    """
    promised, seen, var = [], [], []
    for fam, ds in e.decisions.items():
        if fam.split("_")[-1].startswith("done"):
            continue
        for d in ds:
            half = (d.match // 10) % 2 == 0
            for a, b in ((half, ~half), (~half, half)):
                if min(a.sum(), b.sum()) < config.MIN_DECISIONS:
                    continue
                f = fit_family([d.part(a)], e.weights[fam])[0][0]
                other = d.part(b)
                lab = np.array([str(x) for x in other.label])
                able = [i for i, l in enumerate(f.labels) if l not in (OTHER, KEEP) and f.n[i] >= config.MIN_PICKS // 2
                        and config.MIN_PICKS // 2 <= (lab == str(l)).sum() < len(lab)]
                if not able:
                    continue
                edge = {i: f.linear(f.versus_rest(i))[0] for i in able}
                best = max(edge, key=edge.get)
                m = lab == str(f.labels[best])
                promised.append(edge[best]); seen.append(other.resid[m].mean() - other.resid[~m].mean())
                v = other.chance * (1 - other.chance)
                var.append(v[m].sum() / m.sum() ** 2 + v[~m].sum() / (~m).sum() ** 2)
    if not promised:
        return {"n": 0}
    w = 1 / np.array(var)
    # Decisions share games, so this error is a little too small.
    return {"n": len(promised), "promised": float(np.average(promised, weights=w)),
            "seen": float(np.average(seen, weights=w)), "se": float(w.sum() ** -0.5)}


def views(heroes: dict) -> dict:
    """How often scoring items from the opening alone would have overruled the common pick, and how often
    the finish agreed. The gap shows how much players change plan because of how the game goes."""
    recs = [r for h in heroes.values() for p in h["positions"].values() for r in [*p["slots"], p["boots"], p["max1"]]
            if r["status"] == "ok"]
    return {"decisions": len(recs), "opening": sum(r["opening"] for r in recs), "both": sum(r["switched"] for r in recs)}


def tally(heroes: dict) -> dict:
    c = Counter()
    for h in heroes.values():
        for p in h["positions"].values():
            recs = [p["start"], p["boots"], p["max1"], *p["slots"], *p["talents"]]
            recs += [x for n in p["neutrals"] for x in (n["artifact"], n["enchant"])]
            for r in recs:
                c[r["grade"] if r["status"] == "ok" else "none"] += 1
                c["switched"] += bool(r.get("switched"))
    return dict(c)


def collect(store, crawler) -> dict:
    c = load()
    records = list(store.records())
    est = crawler.estimate()
    per = Counter(p["h"] for r in records for p in r["players"])
    heroes = {str(h): {"games": per[int(h)], "positions": {}} for h in c["heroes"]}
    out = {"patch": config.PATCH, "from": config.PATCH_START, "to": max((r["start"] for r in records), default=None),
           "first": min((r["start"] for r in records), default=None), "matches": len(records), "heroes": heroes,
           "estimate": est, "dropped": store.counts(), "target": config.TARGET_GAMES, "focus": crawler.focus,
           "rules": {"min_decisions": config.MIN_DECISIONS, "min_picks": config.MIN_PICKS, "min_players": config.MIN_PLAYERS, "min_rank": config.MIN_RANK,
                     "position_share": config.POSITION_SHARE}}
    if len(records) >= 200:  # the win-chance model needs this much before any verdict means something
        e = Engine(records)
        paths = e.run()
        for (h, pos), path in paths.items():
            heroes[str(h)]["positions"][str(pos)] = hero_position(e, (h, pos), path)
        for (h, pos), rows in e.rows.items():
            heroes[str(h)].setdefault("split", {})[str(pos)] = len(rows)
        out["check"] = e.base.check
        out["placebo"] = placebo(e)
        out["replicate"] = replicate(e)
        out["tally"], out["views"] = tally(heroes), views(heroes)
        out["players"] = len({r.who for rs in e.rows.values() for r in rs})
        out["tiers"] = e.tier_of
    return out
