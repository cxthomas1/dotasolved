"""From normalised matches to one recommended build per hero and position."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from . import config
from .baseline import Baseline, Game
from .constants import BOOTS, item_class, load
from .shrink import Decision, Fit, fit_family

FIRST_ITEM_FROM = 300     # the first big item is judged from 5:00
QUICK_UPGRADE = 360       # a part finished under 6 minutes before its upgrade is not its own slot
SLOTS = 6
TIER_FROM = {1: 0, 2: 15 * 60, 3: 30 * 60, 4: 50 * 60}  # neutral tiers since 7.42
OTHER = "other"


class Row:
    """One hero in one match."""
    __slots__ = ("g", "i", "p", "hero", "pos", "win", "who", "majors", "buys")

    def __init__(self, g: Game, i: int, names: dict):
        p = g.rec["players"][i]
        self.g, self.i, self.p, self.hero, self.pos = g, i, p, p["h"], p["pos"]
        self.win = float(g.win == p["rad"])
        self.who = p["acc"] or f"anon{g.id}"
        self.buys = [(t, names[k]) for t, k in p["buys"] if k in names]
        self.majors = major_items(self.buys)


def major_items(buys: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Finished big items in order, first copy only, without parts that were upgraded at once."""
    cls, items = item_class(), load()["items"]
    seen, out = set(), []
    for t, k in buys:
        if cls.get(k) == "major" and k not in seen:
            seen.add(k); out.append((t, k))
    drop = set()
    for t, k in out:
        for t2, k2 in out:
            if k2 != k and k in items[k2]["parts"] and 0 <= t2 - t <= QUICK_UPGRADE:
                drop.add(k)
    return [(t, k) for t, k in out if k not in drop]


def base_parts(k: str, depth=0) -> Counter:
    parts = load()["items"].get(k, {}).get("parts") or []
    if not parts or depth > 4:
        return Counter([k])
    return sum((base_parts(x, depth + 1) for x in parts), Counter())


def intended(row: Row, after: int, options: list[str]) -> str | None:
    """What an unfinished game was building towards, from the parts bought since the last item.

    Without this, only games that lasted long enough to finish the item would count, which
    flatters expensive items.
    """
    items = load()["items"]
    have = Counter(k for t, k in row.buys if t > after)
    best, score = None, 0
    for o in options:
        got = sum(items[k]["cost"] * min(n, have[k]) for k, n in base_parts(o).items() if k in items and items[k]["cost"] >= 400)
        if got > score:
            best, score = o, got
        elif got == score:
            best = None if got else best  # ambiguous parts say nothing
    return best if best and score >= 0.25 * items[best]["cost"] else None


class Engine:
    def __init__(self, records):
        self.games = [Game(r) for r in records]
        c = load()
        self.names = {v["id"]: k for k, v in c["items"].items()}
        self.base = Baseline(self.games, sorted({p["h"] for g in self.games for p in g.rec["players"]}))
        self.rows: dict[tuple[int, int], list[Row]] = defaultdict(list)
        for g in self.games:
            for i in range(10):
                r = Row(g, i, self.names)
                self.rows[(r.hero, r.pos)].append(r)
        self.tier_of = self._neutral_tiers()
        self.decisions: dict[str, list[Decision]] = defaultdict(list)
        self.fits: dict[tuple, Fit] = {}
        self.weights: dict[str, np.ndarray] = {}  # how much options differ, per family

    # --- building decisions -------------------------------------------------
    def decision(self, key, family, picks) -> Decision | None:
        """picks: (row, option, second at which the choice was made)"""
        picks = [(r, o, t) for r, o, t in picks if o is not None]
        if len(picks) < config.MIN_OPTION:
            return None
        count = Counter(o for _, o, _ in picks)
        label = [o if count[o] >= config.MIN_OPTION else OTHER for _, o, _ in picks]
        chance = self.base.predict_many([(r.g, r.i, t) for r, _, t in picks])
        win = np.array([r.win for r, _, _ in picks])
        return Decision(key, family, label, win - chance, chance, [r.who for r, _, _ in picks], frozenset([OTHER]),
                        match=np.array([r.g.id for r, _, _ in picks]))

    def add(self, d: Decision | None):
        if d is not None:
            self.decisions[d.family].append(d)
        return d

    def fit(self, family: str, pooled_prior: bool = False):
        ds = self.decisions[family]
        if pooled_prior:
            self._pool(ds)
        fits, w = fit_family(ds)
        for d, f in zip(ds, fits):
            self.fits[d.key] = f
        self.weights[family] = w
        return w

    @staticmethod
    def _pool(ds: list[Decision]):
        """Prior for an item on one hero: how it did for the other heroes in the same position."""
        total = defaultdict(lambda: np.zeros(3))
        mine = []
        for d in ds:
            part = {}
            centre = d.resid.mean()
            for l in set(d.label) - {OTHER}:
                m = np.array([x == l for x in d.label])
                part[l] = np.array([(d.resid[m] - centre).sum(), (d.chance[m] * (1 - d.chance[m])).sum(), m.sum()])
                total[(d.key[2], l)] += part[l]
            mine.append(part)
        for d, part in zip(ds, mine):
            for l, v in part.items():
                s, var, n = total[(d.key[2], l)] - v
                if n >= 50:
                    se2, spread = var / n ** 2, 0.015 ** 2  # item-wide averages rarely differ by more than ~3 points
                    k = spread / (spread + se2)
                    d.prior[l] = (k * s / n, spread * (1 - k))

    # --- each part of a build -----------------------------------------------
    def _neutral_tiers(self) -> dict[str, int]:
        """dotaconstants lost the tier field, so read tiers off the earliest times each item is crafted."""
        times = defaultdict(list)
        for g in self.games:
            for p in g.rec["players"]:
                for t, k, _ in p["neutral"]:
                    if k:
                        times[k].append(t)
        out = {}
        for k, ts in times.items():
            if len(ts) >= 10:
                early = np.percentile(ts, 3)
                out[k] = max(tier for tier, start in TIER_FROM.items() if early >= start - 5)
        return out

    def start_items(self, r: Row) -> tuple[str, ...]:
        return tuple(sorted(k for t, k in r.buys if t <= 0 and k != "tpscroll"))

    def commonly_played(self) -> list[tuple[int, int]]:
        per_hero = Counter()
        for (h, _), rs in self.rows.items():
            per_hero[h] += len(rs)
        return sorted(k for k, rs in self.rows.items() if len(rs) / per_hero[k[0]] >= config.POSITION_SHARE)

    def prepare(self, keys):
        """Decisions that do not depend on an earlier recommendation."""
        for h, pos in keys:
            rows = self.rows[(h, pos)]
            self.add(self.decision(("start", h, pos), "start", [(r, self.start_items(r) or None, 0) for r in rows]))
            self.add(self.decision(("boots", h, pos), "boots", [
                (r, next((k for _, k in r.buys if k in BOOTS), None),
                 next((t for t, k in r.buys if k in BOOTS), 0)) for r in rows]))
            tal = {t["id"]: t for t in load()["heroes"][str(h)]["talents"]}
            for tier, lvl in ((1, 10), (2, 15), (3, 20), (4, 25)):
                picks = []
                for r in rows:
                    first = next((s for s in r.p["skills"] if s in tal and tal[s]["tier"] == tier), None)
                    when = r.p["lvl_t"][lvl - 1]
                    if first and when is not None:
                        picks.append((r, first, when))
                self.add(self.decision(("talent", h, pos, tier), "talent", picks))
            for tier in TIER_FROM:
                art, enc = [], []
                for r in rows:
                    first = next(((t, k, e) for t, k, e in r.p["neutral"] if self.tier_of.get(k) == tier), None)
                    if first:
                        art.append((r, first[1], first[0])); enc.append((r, first[2], first[0]))
                self.add(self.decision(("artifact", h, pos, tier), "artifact", art))
                self.add(self.decision(("enchant", h, pos, tier), "enchant", enc))
            self.add(self.decision(("max1", h, pos), "skill", [(r, *self.max_choice(r, h, 0)) for r in rows]))
        for fam in ("start", "boots", "talent", "skill"):
            self.fit(fam)
        for fam in ("artifact", "enchant"):
            self.fit(fam, pooled_prior=True)

    def item_order(self, keys):
        """Walk down the build: each slot only looks at games that already own the slots above it."""
        path = {k: [] for k in keys}
        alive = set(keys)
        for slot in range(1, SLOTS + 1):
            made = {}
            for key in sorted(alive):
                h, pos = key
                have, picks, done = set(path[key]), [], []
                pending = []
                for r in self.rows[key]:
                    m = r.majors
                    if {k for _, k in m[:slot - 1]} != have or len(m) < slot - 1:
                        continue
                    since = m[slot - 2][0] if slot > 1 else FIRST_ITEM_FROM
                    if len(m) >= slot:
                        since = min(since, m[slot - 1][0])
                        picks.append((r, m[slot - 1][1], since)); done.append((r, m[slot - 1][1], m[slot - 1][0]))
                    elif r.g.dur > since:
                        pending.append((r, since))
                options = [o for o, n in Counter(o for _, o, _ in picks).items() if n >= config.MIN_OPTION]
                guessed = [(r, intended(r, t, options), t) for r, t in pending]
                d = self.add(self.decision(("item", h, pos, slot), f"item{slot}", picks + guessed))
                if d:
                    self.add(self.decision(("item_done", h, pos, slot), f"item_done{slot}", done))
                    made[key] = dict(reached=len(picks) + len(pending), finished=len(picks),
                                     guessed=sum(o is not None for _, o, _ in guessed), picks=done)
            self.fit(f"item{slot}", pooled_prior=True)
            self.fit(f"item_done{slot}", pooled_prior=True)
            for key in list(alive):
                rec = self.recommend(("item", *key, slot), ("item_done", *key, slot)) if key in made else None
                if not rec or rec["status"] != "ok":
                    alive.discard(key)
                    if rec:
                        path[key].append(None); self.slot_info[key].append((made[key], rec))
                    continue
                path[key].append(rec["pick"]); self.slot_info[key].append((made[key], rec))
        return path

    def max_choice(self, r: Row, hero: int, after: int):
        """Which basic ability is maxed first, seen after 8 points, judged from level 4."""
        tal = {t["id"] for t in load()["heroes"][str(hero)]["talents"]} | {730}
        seq = [s for s in r.p["skills"] if s not in tal]
        when = r.p["lvl_t"][3]
        if len(seq) < 8 or when is None:
            return None, 0
        count = Counter(seq[:8]).most_common()
        if len(count) > 1 and count[0][1] == count[1][1]:
            return None, 0
        return count[0][0], when

    # --- verdicts -----------------------------------------------------------
    def recommend(self, key, check_key=None) -> dict:
        """Take the most common pick unless another is better with 90% probability; then grade it."""
        f = self.fits.get(key)
        if f is None:
            return {"status": "none", "n": 0}
        real = [i for i, l in enumerate(f.labels) if l != OTHER]
        total = int(f.n.sum())
        base = {"status": "none", "n": total}
        if not real or total < config.MIN_DECISIONS:
            return base
        common = max(real, key=lambda i: f.n[i])
        if f.n[common] < config.MIN_PICKS:
            return base
        able = [i for i in real if f.n[i] >= config.MIN_PICKS]
        better = {i: f.prob_above(f.pair(i, common)) for i in able if i != common}
        pick = max(better, key=better.get) if better and max(better.values()) >= config.SWITCH_PROB else common
        rivals = [i for i in able if i != pick]
        beats = min((f.prob_above(f.pair(pick, i)) for i in rivals), default=None)
        close = min((f.prob_above(f.pair(pick, i), -0.02) for i in rivals), default=None)
        check = None
        if check_key and (g := self.fits.get(check_key)) and f.labels[pick] in g.labels:
            j = g.labels.index(f.labels[pick])
            check = min((g.prob_above(g.pair(j, g.labels.index(f.labels[i]))) for i in rivals if f.labels[i] in g.labels), default=None)
        share = f.n[pick] / total
        if beats is None:
            grade, why = ("medium", "nearly everyone picks this, so there is nothing to test it against") if share >= 0.8 else \
                         ("low", "no alternative has enough games to compare")
        elif beats >= config.HIGH_PROB and (check is None or check >= 0.70):
            grade, why = "high", "beats every alternative with enough games"
        elif beats >= config.SWITCH_PROB and (check is None or check >= 0.70):
            grade, why = "medium", "probably better than every alternative with enough games"
        elif close >= 0.80 and share >= 0.4:
            grade, why = "medium", "most common pick; no alternative is clearly better or clearly worse"
        else:
            grade, why = "low", "the data cannot separate it from the alternatives"
        if check is not None and beats is not None and beats >= config.SWITCH_PROB and check < 0.70:
            why = "looks better from the decision, but not from the moment it is finished"
        order = [pick] + sorted((i for i in able if i != pick), key=lambda i: -f.n[i])
        for a in range(1, len(order) - 1):  # by popularity, but a clearly better option moves up
            for b in range(len(order) - 1, a, -1):
                if f.prob_above(f.pair(order[b], order[b - 1])) >= config.SWITCH_PROB:
                    order[b - 1], order[b] = order[b], order[b - 1]
        opts = []
        for i in sorted(real, key=lambda i: -f.n[i]):
            a = f.versus_rest(i)
            lo, hi = f.interval(a, config.CRED)
            opts.append({"id": f.labels[i], "n": int(f.n[i]), "share": f.n[i] / total, "raw": float(f.raw[i]),
                         "edge": f.linear(a)[0], "lo": lo, "hi": hi})
        return {"status": "ok", "n": total, "pick": f.labels[pick], "common": f.labels[common], "share": share,
                "picks": int(f.n[pick]), "grade": grade, "why": why, "p_best": beats, "switched": pick != common,
                "order": [f.labels[i] for i in order], "options": opts}

    def run(self) -> dict:
        self.slot_info = defaultdict(list)
        keys = [k for k in self.commonly_played() if len(self.rows[k]) >= config.MIN_DECISIONS]
        self.prepare(keys)
        path = self.item_order(keys)
        return {k: path[k] for k in keys}
