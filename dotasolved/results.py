"""Collect verdicts and lists into plain data for the page."""
from __future__ import annotations

from collections import Counter

import numpy as np

from . import checks, config, lists
from .builds import DIFFER, KEEP, TIER_FROM, Engine
from .constants import load
from .games import start_items
from .lists import minutes

NOTES = {"Lone Druid": "Items cover the hero and the bear together. The data does not say who carries what. Only the final build leaves the bear out."}


def slim(rec: dict) -> dict:
    """Round, and cut long lists of options, but never the pick itself."""
    def small(x):
        x = x.item() if isinstance(x, np.generic) else x
        return round(x, 4) if isinstance(x, float) else x
    out = {k: small(v) for k, v in rec.items() if k != "options"}
    if "options" in rec:
        out["options"] = [{k: small(v) for k, v in o.items()} for n, o in enumerate(rec["options"])
                          if n < 8 or o["id"] in (rec["pick"], rec["common"], rec["rival"], KEEP)]
    if "trend" in rec:
        t = rec["trend"]
        keep = {k for k in t["recent"] if max(t["recent"][k], t["early"][k]) >= 0.05}
        out["trend"] = t | {side: {k: round(t[side][k], 3) for k in keep} for side in ("recent", "early")}
    return out


def with_state(e: Engine, key, rec: dict) -> dict:
    """Add the options that players take much more often when far ahead or behind."""
    if rec["status"] == "ok" and (s := lists.by_state(e.at[key], e.lead[key], [o["id"] for o in rec["options"] if o["n"] >= config.MIN_PICKS])):
        rec["state"] = s
    return rec


def hero_position(e: Engine, key, path, pairs) -> dict:
    h, pos = key
    rows, slots = e.rows[key], []
    for n, (info, rec) in enumerate(e.slot_info[key], 1):
        s = with_state(e, ("item", *key, n), slim(rec)) | {k: info[k] for k in ("reached", "finished", "guessed")}
        if rec["status"] == "ok":
            for o in s["options"]:
                if ts := [t for i, t in info["picks"] if i == o["id"]]:
                    o["when"] = minutes(ts)
            parts = load()["items"][rec["pick"]]["parts"]
            s["upgrades"] = next((k for k in path if k in parts and k != rec["pick"]), None)
            s["when"] = next(o["when"] for o in s["options"] if o["id"] == rec["pick"])
            s["owned"] = lists.owned(rows, rec["pick"])
        slots.append(s)
    boots = with_state(e, ("boots", *key), slim(e.recommend(("boots", *key))))
    if boots["status"] == "ok":
        boots["when"] = minutes([t for r in rows for t, k in r.buys if k == boots["pick"]])
    # What comes later depends on the build, so look at games that share it.
    path = [k for k in path if k]
    same, steps = lists.follows(rows, path)
    first = [r for r in rows if r.majors and r.majors[0][1] == path[0]] if path else []
    branches = []
    if not path and slots and slots[0]["status"] == "ok":  # split at the first item: one list per option
        for o in slots[0]["options"]:
            if o["n"] >= config.MIN_PICKS:
                mine = [r for r in rows if r.majors and r.majors[0][1] == o["id"]]
                branches.append({"after": o["id"], "games": len(mine), "next": lists.next_item(mine), "later": lists.later_items(mine, [o["id"]], boots.get("pick")), "shard": lists.shard(mine)})
    m1, m2 = (slim(e.recommend((m, *key))) for m in ("max1", "max2"))
    out = {
        "games": len(rows), "wins": int(sum(r.win for r in rows)), "players": len({r.who for r in rows}),
        "start": start_data(e, key, rows), "early": lists.small_items(first if len(first) >= config.MIN_DECISIONS else rows), "boots": boots | {"never": lists.no_boots(rows)},
        "slots": slots, "later": lists.later_items(same, path, boots.get("pick")) | {"steps": steps},
        "sold": lists.sold(same, path, boots.get("pick")) if steps == len(path) else None, "early_after": path[0] if len(first) >= config.MIN_DECISIONS else None, "shard": lists.shard(same), "branches": branches,
        "second": lists.second_build(rows, boots.get("pick")), "final": lists.final_build(rows, [k for k in (boots.get("pick"), *path, *(s["pick"] for s in slots if s["status"] == "ok" and s.get("split"))) if k]), "against": lists.own_answers(rows, pairs),
        "max1": m1, "max2": m2, "skills": lists.ability_table(rows, m1.get("pick"), m2.get("pick")),
        "talents": [slim(e.recommend(("talent", h, pos, t))) for t in (1, 2, 3, 4)],
        "neutrals": [{"tier": t, "artifact": slim(e.recommend(("artifact", h, pos, t))),
                      "enchant": slim(e.recommend(("enchant", h, pos, t)))} for t in TIER_FROM],
    }
    if pos >= 4:
        out["support"] = lists.support_spending(rows)
    return out


def start_data(e: Engine, key, rows) -> dict:
    """The verdict on the kinds of start. Each kind also gets the most common complete start among its
    games, because that is what one can really buy, and what players most often add to the shared items."""
    items, d, rec = load()["items"], e.at.get(("start", *key)), slim(e.recommend(("start", *key)))
    name = lambda x: ",".join(x) if isinstance(x, tuple) else x
    cost = lambda ks: sum(items[k]["cost"] for k in ks)
    if rec["status"] == "ok":
        sets, by = [s for r in rows if (s := start_items(r))], {}
        for s, l in zip(sets, d.label):
            by.setdefault(l, []).append(s)
        for o in rec["options"]:
            if o["id"] == DIFFER:
                continue
            core, group = Counter(o["id"]), by[o["id"]]
            (full, n), = Counter(group).most_common(1)
            extra = Counter(k for s in group for k in Counter(s) - core)
            o["cost"] = cost(o["id"])
            o["within"] = sum(Counter(s) >= core for s in sets)  # every start that holds these items
            o["rest"] = any(core < Counter(x["id"]) for x in rec["options"] if x["id"] != DIFFER)
            o["full"] = {"id": name(full), "n": n, "cost": cost(full)}
            o["added"] = [{"id": k, "n": m, "share": round(m / len(group), 3)} for k, m in extra.most_common(8) if m / len(group) >= 0.10 and m >= 5]
        for o in rec["options"]:
            o["id"] = name(o["id"])
        rec |= {k: name(rec[k]) for k in ("pick", "common", "rival", "strongest")} | {
            "order": [name(x) for x in rec["order"]], "beats": [[name(x) for x in p] for p in rec["beats"]]}
    # Mids start with little and keep the rest for Bottle.
    left = [600 - cost(s) for r in rows if (s := start_items(r))]
    long = [r for r in rows if r.g.dur >= 180]
    when = [t for r in long if (t := next((t for t, k in r.buys if k == "bottle"), None)) is not None and t <= 180]
    if left and np.median(left) >= 150 and len(when) >= 0.5 * len(long):
        rec["bottle"] = {"left": int(np.median(left)), "share": round(len(when) / len(long), 3), "second": int(np.median(when))}
    return rec


def verdicts(p: dict):
    """Every verdict of one hero and position, with its kind."""
    yield from ((k, p[k]) for k in ("start", "boots", "max1", "max2"))
    yield from (("item", s) for s in p["slots"])
    yield from (("talent", t) for t in p["talents"])
    yield from ((k, n[k]) for n in p["neutrals"] for k in ("artifact", "enchant"))


def tally(heroes: dict) -> dict:
    """Counts of grades, and how the item steps fare when only the opening is scored. The gap between
    `opening` and `both` shows how much players change plan because of how the game goes."""
    c, two = Counter(), Counter()
    for h in heroes.values():
        for p in h["positions"].values():
            for kind, r in verdicts(p):
                ok = r["status"] == "ok"
                c[r["grade"] if ok else "none"] += 1
                c["switched"] += bool(r.get("switched")); c["tested"] += bool(r.get("tested"))
                if ok and kind in ("item", "boots", "max1", "max2"):
                    two["decisions"] += 1; two["opening"] += r["opening"]; two["both"] += r["switched"]
    return {"tally": dict(c), "views": dict(two)}


def collect(store, crawler) -> dict:
    c = load()
    records = list(store.records())
    per = Counter(p["h"] for r in records for p in r["players"])
    heroes = {h: {"games": per[int(h)], "positions": {}} | ({"note": NOTES[v["name"]]} if v["name"] in NOTES else {})
              for h, v in c["heroes"].items()}
    out = {"patch": config.PATCH, "from": config.PATCH_START, "to": max((r["start"] for r in records), default=None),
           "first": min((r["start"] for r in records), default=None), "matches": len(records), "heroes": heroes,
           "estimate": crawler.estimate(), "dropped": store.counts(), "target": config.TARGET_GAMES,
           "focus_target": config.FOCUS_GAMES, "focus": crawler.focus,
           "rules": {"min_decisions": config.MIN_DECISIONS, "min_picks": config.MIN_PICKS, "min_players": config.MIN_PLAYERS, "final": lists.ENOUGH_FINAL,
                     "min_rank": config.MIN_RANK, "position_share": config.POSITION_SHARE}}
    if len(records) >= config.MIN_MATCHES:  # the win-chance model needs this much before any verdict means something
        e = Engine(records)
        paths = e.run()
        pairs = lists.answers(e.rows)
        for (h, pos), path in paths.items():
            heroes[str(h)]["positions"][str(pos)] = hero_position(e, (h, pos), path, pairs[lists.ROLES[pos]])
        for (h, pos), rows in e.rows.items():
            heroes[str(h)].setdefault("split", {})[str(pos)] = len(rows)
        out |= {"check": e.base.check, "placebo": checks.placebo(e), "power": checks.power(e),
                "replicate": checks.replicate(e), "players": len({r.who for rs in e.rows.values() for r in rs}), **tally(heroes)}
    return out
