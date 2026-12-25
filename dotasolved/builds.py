"""From normalised matches to one recommended build per hero and position."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from . import config
from .baseline import Baseline, Game
from .constants import BOOTS, item_class, load
from .shrink import Decision, Fit, fit_family

FIRST_ITEM_FROM = 300     # the first big item is judged from 5:00
SAME_TRIP = 60            # a part finished this shortly before its upgrade was bought together with it
SLOTS = 8
SET_BUDGET = 600          # starting gold
TIER_FROM = {1: 0, 2: 15 * 60, 3: 30 * 60, 4: 50 * 60}  # neutral tiers since 7.42
OTHER = "other"
CORE, DIFFER = "core", "differ"  # starting items: has the common core, or starts another way
CORE_SHARE = 1 / 3
KEEP = "keep"             # neutral items: keep the old artifact, take only a new enchantment
TAKE = 3                  # each artifact is offered in one game of three
ATTRIBUTES = 730
SPREAD = 0.015            # item-wide averages rarely differ by more than about 3 points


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
    """Finished big items in order, first copy only. A finished part (Yasha) is its own step and the
    upgrade (Manta) the next one. Naming the first step after a later purchase would label it by how well
    the game went on, and that alone makes upgrades look good."""
    cls, items = item_class(), load()["items"]
    seen, out = set(), []
    for t, k in buys:
        if cls.get(k) == "major" and k not in seen:
            seen.add(k); out.append((t, k))
    drop = set()
    for t, k in out:
        for t2, k2 in out:
            if k2 != k and k in items[k2]["parts"] and 0 <= t2 - t <= SAME_TRIP:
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


def used_up(buys: list[tuple[int, str]]) -> set[str]:
    """Items that later became part of another item in the same game. For descriptive lists only."""
    items, out = load()["items"], set()
    for t, k in buys:
        if any(t2 >= t and k in items[k2]["parts"] for t2, k2 in buys if k2 != k):
            out.add(k)
    return out


def ability_points(r: Row) -> list[int]:
    """Ability levels in the order taken, without talents and attributes."""
    tal = {t["id"] for t in load()["heroes"][str(r.hero)]["talents"]} | {ATTRIBUTES}
    return [s for s in r.p["skills"] if s not in tal]


def common_core(sets: list[tuple[str, ...]]) -> Counter:
    """The items most starts share: add the most common next item while a third of all games still fit.
    Whole sets differ by a branch or a ward, so nearly every exact set is too rare to judge."""
    core, pool = Counter(), [Counter(s) for s in sets]
    while pool:
        more = Counter(k for s in pool for k in s if s[k] > core[k])
        if not more:
            break
        k, n = max(more.items(), key=lambda x: (x[1], x[0]))
        if n < CORE_SHARE * len(sets):
            break
        core[k] += 1
        pool = [s for s in pool if s[k] >= core[k]]
    return core


def first_maxed(r: Row) -> tuple[int, int] | None:
    """(ability, points spent by then) for the first ability to reach level 4, if by the tenth point."""
    got = Counter()
    for n, a in enumerate(ability_points(r)[:10], 1):
        got[a] += 1
        if got[a] == 4:
            return a, n
    return None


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
        self.asked: Counter = Counter()  # games behind each decision, also when too few to fit
        self.core: dict[tuple, Counter] = {}  # common starting items per hero and position
        self.skill = self._player_sd()

    # --- building decisions -------------------------------------------------
    def decision(self, key, family, picks) -> Decision | None:
        """picks: (row, option, second at which the choice was made)"""
        picks = [(r, o, t) for r, o, t in picks if o is not None]
        self.asked[key] = len(picks)
        if len(picks) < config.MIN_OPTION:
            return None
        count = Counter(o for _, o, _ in picks)
        label = [o if count[o] >= config.MIN_OPTION else OTHER for _, o, _ in picks]
        chance = self.base.predict_many([(r.g, r.i, t) for r, _, t in picks])
        win = np.array([r.win for r, _, _ in picks])
        return Decision(key, family, label, win - chance, chance, [r.who for r, _, _ in picks], frozenset([OTHER]),
                        match=np.array([r.g.id for r, _, _ in picks]), skill=self.skill)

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

    def _player_sd(self) -> float:
        """How much players' strength varies beyond the model: the covariance of one player's results."""
        by = defaultdict(list)
        rows = [r for rs in self.rows.values() for r in rs if r.p["acc"]]
        if rows:
            chance = self.base.predict_many([(r.g, r.i, 0) for r in rows])
            for r, c in zip(rows, chance):
                by[r.who].append(r.win - c)
        both = sum(sum(v) ** 2 - sum(x * x for x in v) for v in by.values())
        pairs = sum(len(v) * (len(v) - 1) for v in by.values())
        return float(np.sqrt(np.clip(both / pairs if pairs >= 200 else 0.01, 0.05 ** 2, 0.15 ** 2)))

    @staticmethod
    def _pool(ds: list[Decision]):
        """Prior for an item on one hero: how it did for the other heroes in the same position."""
        total, own = defaultdict(lambda: np.zeros(3)), defaultdict(lambda: np.zeros(3))
        for d in ds:
            centre = d.resid.mean()
            for l in set(d.label) - {OTHER}:
                m = np.array([x == l for x in d.label])
                part = np.array([(d.resid[m] - centre).sum(), (d.chance[m] * (1 - d.chance[m])).sum(), m.sum()])
                total[(d.key[2], l)] += part
                own[(d.key[1], d.key[2], l)] += part  # all tiers of this hero, which share games
        for d in ds:
            for l in set(d.label) - {OTHER}:
                s, var, n = total[(d.key[2], l)] - own[(d.key[1], d.key[2], l)]
                k = SPREAD ** 2 / (SPREAD ** 2 + var / n ** 2) if n >= 1 and var > 0 else 0.0
                d.prior[l] = (k * s / max(n, 1), SPREAD ** 2 * (1 - k))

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

    def start_items(self, r: Row) -> tuple[str, ...] | None:
        """What the player owned at the horn. None if the log misses it, or shows more than the gold
        allows because something was sold back."""
        items = load()["items"]
        got = Counter(k for t, k in r.buys if t < 0 and k != "tpscroll")
        for k, n in list(got.items()):
            got -= Counter({x: c * n for x, c in Counter(items[k]["parts"]).items()})
        cost = sum(items[k]["cost"] * n for k, n in got.items())
        return tuple(sorted(got.elements())) if 0 < cost <= SET_BUDGET else None

    def tier(self, t: int, artifact: str | None) -> int | None:
        """Tier of a craft. One that keeps the old artifact has only its time to go by."""
        if artifact:
            return self.tier_of.get(artifact)
        return max((n for n, start in TIER_FROM.items() if t >= start - 5), default=None)

    def commonly_played(self) -> list[tuple[int, int]]:
        per_hero = Counter()
        for (h, _), rs in self.rows.items():
            per_hero[h] += len(rs)
        return sorted(k for k, rs in self.rows.items() if len(rs) / per_hero[k[0]] >= config.POSITION_SHARE)

    def prepare(self, keys):
        """Decisions that do not depend on an earlier recommendation."""
        for h, pos in keys:
            rows = self.rows[(h, pos)]
            sets = [(r, s) for r in rows if (s := self.start_items(r))]
            core = self.core[(h, pos)] = common_core([s for _, s in sets])
            self.add(self.decision(("start", h, pos), "start",
                                   [(r, CORE if core and Counter(s) >= core else DIFFER, 0) for r, s in sets]))
            self._boots(h, pos, rows)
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
                    first = next(((t, k, e) for t, k, e in r.p["neutral"] if self.tier(t, k) == tier), None)
                    if first and (first[1] or tier > 1):
                        art.append((r, first[1] or KEEP, first[0])); enc.append((r, first[2], first[0]))
                self.add(self.decision(("artifact", h, pos, tier), "artifact", art))
                self.add(self.decision(("enchant", h, pos, tier), "enchant", enc))
            maxed = [(r, m, r.p["lvl_t"]) for r in rows if (m := first_maxed(r))]
            self.add(self.decision(("max1", h, pos), "skill", [(r, m[0], lv[3]) for r, m, lv in maxed if lv[m[1] - 1] is not None]))
            self.add(self.decision(("max1_done", h, pos), "skill_done",
                                   [(r, m[0], lv[m[1] - 1]) for r, m, lv in maxed if lv[m[1] - 1] is not None]))
        for fam in ("start", "boots", "boots_done", "talent", "skill", "skill_done"):
            self.fit(fam)
        for fam in ("artifact", "enchant"):
            self.fit(fam, pooled_prior=True)

    def _boots(self, h, pos, rows):
        """Which boots, from the moment plain boots are bought (or 5:00) and from the finish."""
        done, pending = [], []
        for r in rows:
            plain = next((t for t, k in r.buys if k == "boots"), FIRST_ITEM_FROM)
            first = next(((t, k) for t, k in r.buys if k in BOOTS), None)
            if first:
                done.append((r, first[1], min(plain, first[0]), first[0]))
            elif r.g.dur > plain:
                pending.append((r, plain))
        options = [o for o, n in Counter(o for _, o, _, _ in done).items() if n >= config.MIN_OPTION]
        self.add(self.decision(("boots", h, pos), "boots", [(r, o, t) for r, o, t, _ in done]
                               + [(r, intended(r, t, options), t) for r, t in pending]))
        self.add(self.decision(("boots_done", h, pos), "boots_done", [(r, o, t) for r, o, _, t in done]))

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
                rec = self.recommend(("item", *key, slot)) if key in made else None
                if not rec or rec["status"] != "ok":
                    alive.discard(key)
                    if rec:
                        path[key].append(None); self.slot_info[key].append((made[key], rec))
                    continue
                path[key].append(rec["pick"]); self.slot_info[key].append((made[key], rec))
        return path

    # --- verdicts -----------------------------------------------------------
    SECOND = {"item": "item_done", "boots": "boots_done", "max1": "max1_done"}

    def recommend(self, key) -> dict:
        """Take the most common pick unless another is better with 90% probability; then grade it.

        Items, boots and max-first are scored twice. From when the choice opened, which includes the cost
        of saving up but is fooled when players change plan because of how the game goes. And from when it
        was finished, which cannot be fooled that way but ignores the saving. Every claim needs both.
        """
        if key[0] == "start":
            return self._start(key)
        f, two = self.fits.get(key), key[0] in self.SECOND
        g = self.fits.get((self.SECOND[key[0]], *key[1:])) if two else None
        none = {"status": "none", "n": self.asked[key] if f is None else int(f.n.sum()), "limit": "games"}
        if f is None:
            return none
        real = [i for i, l in enumerate(f.labels) if l not in (OTHER, KEEP)]
        total = int(f.n.sum())
        if total < config.MIN_DECISIONS:
            return none
        if not real:
            return none | {"limit": "picks"}
        common = max(real, key=lambda i: f.n[i])
        if f.n[common] < config.MIN_PICKS:
            return none | {"limit": "picks"}
        if f.players[common] < config.MIN_PLAYERS:
            return none | {"limit": "players"}
        in_g = {i: g.labels.index(l) for i, l in enumerate(f.labels) if l in g.labels} if g else {}

        def sure(i, j, x=0.0, opening_only=False):
            """Probability that i beats j by more than x: the lower of the two scorings."""
            p = f.prob_above(f.pair(i, j), x)
            if not two or opening_only:
                return p
            return min(p, g.prob_above(g.pair(in_g[i], in_g[j]), x)) if i in in_g and j in in_g else min(p, 0.5)

        able = [i for i in real if f.n[i] >= config.MIN_PICKS and f.players[i] >= config.MIN_PLAYERS]
        better = {i: sure(i, common) for i in able if i != common}
        opening = any(sure(i, common, opening_only=True) >= config.SWITCH_PROB for i in better)
        pick = max(better, key=better.get) if better and max(better.values()) >= config.SWITCH_PROB else common
        rivals = [i for i in able if i != pick]
        beats = min((sure(pick, i) for i in rivals), default=None)
        close = min((sure(pick, i, -0.02) for i in rivals), default=None)
        share = f.n[pick] / total
        if beats is None:
            grade, why = ("medium", "nearly everyone picks this, so there is nothing to test it against") if share >= 0.8 else \
                         ("low", "no alternative has enough games to compare")
        elif beats >= config.HIGH_PROB:
            grade, why = "high", "better than every alternative with enough games"
        elif beats >= config.SWITCH_PROB:
            grade, why = "medium", "probably better than every alternative with enough games"
        elif pick != common:
            grade = "medium" if close >= 0.80 else "low"
            why = "better than the most common pick, but not clearly better than every alternative"
        elif close >= 0.80 and share >= 0.4:
            grade, why = "medium", "most common pick, and no alternative is clearly better"
        else:
            grade, why = "low", "the data cannot separate it from the alternatives"
        if opening and pick == common and two:
            why += ". An alternative looks better from when the choice opened, but not from when it was finished"
        opts = [self._option(f, g, i, in_g, total) for i in sorted((i for i, l in enumerate(f.labels) if l != OTHER), key=lambda i: -f.n[i])]
        out = {"status": "ok", "n": total, "pick": f.labels[pick], "common": f.labels[common], "share": share,
               "picks": int(f.n[pick]), "players": int(f.players[pick]), "grade": grade, "why": why, "p_best": beats,
               "switched": pick != common, "opening": opening, "order": self._order(f, pick, able, total), "options": opts}
        if key[0] == "artifact":
            n = int(f.n[f.labels.index(KEEP)]) if KEEP in f.labels else 0
            out["keep"] = {"n": n, "share": n / total} if n else None
        return out

    def _start(self, key) -> dict:
        """The common core of the starting items against every other start. The core is chosen by how
        common it is, never by results, so there is nothing to overrule: only how well it is supported."""
        f = self.fits.get(key)
        total = self.asked[key] if f is None else int(f.n.sum())
        none = {"status": "none", "n": total, "limit": "games"}
        if f is None or total < config.MIN_DECISIONS:
            return none
        i = f.labels.index(CORE) if CORE in f.labels else None
        if i is None or f.n[i] < config.MIN_PICKS:
            return none | {"limit": "picks"}
        if f.players[i] < config.MIN_PLAYERS:
            return none | {"limit": "players"}
        share, j = f.n[i] / total, f.labels.index(DIFFER) if DIFFER in f.labels else None
        p = f.prob_above(f.pair(i, j)) if j is not None and f.n[j] >= config.MIN_PICKS else None
        if p is None:
            grade, why = "medium", "nearly everyone starts with this, so there is nothing to test it against"
        elif p >= config.SWITCH_PROB:
            grade, why = ("high" if p >= config.HIGH_PROB else "medium"), "better than starting another way"
        elif p <= 1 - config.SWITCH_PROB:
            grade, why = "low", "the most common core, but players who start another way do better"
        elif f.prob_above(f.pair(i, j), -0.02) >= 0.80:
            grade, why = "medium", "the most common core, and starting another way is not clearly better"
        else:
            grade, why = "low", "the data cannot separate it from starting another way"
        return {"status": "ok", "n": total, "pick": CORE, "common": CORE, "share": share, "picks": int(f.n[i]),
                "players": int(f.players[i]), "grade": grade, "why": why, "p_best": p, "switched": False, "opening": False,
                "order": [CORE], "options": [self._option(f, None, x, {}, total) for x, l in enumerate(f.labels) if l != OTHER]}

    @staticmethod
    def _option(f, g, i, in_g, total) -> dict:
        """Gain against the mix of other options. With two scorings: their average, and a range over both."""
        views = [(f, i)] + ([(g, in_g[i])] if i in in_g and len(g.labels) > 1 else [])
        edge = [fit.linear(fit.versus_rest(j))[0] for fit, j in views]
        ends = [fit.interval(fit.versus_rest(j), config.CRED) for fit, j in views]
        return {"id": f.labels[i], "n": int(f.n[i]), "share": f.n[i] / total, "players": int(f.players[i]),
                "raw": float(f.raw[i]), "edge": sum(edge) / len(edge), "lo": min(e[0] for e in ends),
                "hi": max(e[1] for e in ends), "open": edge[0] if g else None, "done": edge[1] if len(edge) > 1 else None}

    @staticmethod
    def _order(f, pick, able, total) -> list:
        """The pick, then the rest by popularity, but a clearly better option moves up. For artifacts the
        list ends where players rather keep the old one, given how rarely each artifact is offered."""
        order = [pick] + sorted((i for i in able if i != pick), key=lambda i: -f.n[i])
        for a in range(1, len(order) - 1):
            for b in range(len(order) - 1, a, -1):
                if f.prob_above(f.pair(order[b], order[b - 1])) >= config.SWITCH_PROB:
                    order[b - 1], order[b] = order[b], order[b - 1]
        names = [f.labels[i] for i in order]
        if KEEP in f.labels:
            keep = f.n[f.labels.index(KEEP)]
            names = [f.labels[i] for i in order if i == pick or f.n[i] * TAKE > keep] + [KEEP]
        return names

    def run(self) -> dict:
        self.slot_info = defaultdict(list)
        keys = [k for k in self.commonly_played() if len(self.rows[k]) >= config.MIN_DECISIONS]
        self.prepare(keys)
        path = self.item_order(keys)
        return {k: path[k] for k in keys}
