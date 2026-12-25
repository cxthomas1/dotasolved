"""From normalised matches to one recommended build per hero and position."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from . import config
from .baseline import Baseline
from .constants import load
from .games import (Game, Row, first_boots, first_maxed, intended, intended_boots, maxed, start_cores, start_items)
from .shrink import Decision, Fit, fit_family, phi

FIRST_ITEM_FROM = 300     # the first big item is judged from 5:00
SLOTS = 8
TIER_FROM = {1: 0, 2: 15 * 60, 3: 30 * 60, 4: 50 * 60}  # neutral tiers since 7.42
OTHER = "other"           # options too rare to tell apart
DIFFER = "differ"         # starts that fit none of the common cores: compared, never recommended
KEEP = "keep"             # neutral items: keep the old artifact, take only a new enchantment
TAKE = 3                  # each artifact is offered in one game of three
SHARED = ("item", "artifact", "enchant")  # kinds where an item's effect is partly common to all heroes
SECOND = {"item": "item_done", "boots": "boots_done", "max1": "max1_done", "max2": "max2_done"}
DAY = 86400


def kind(family: str) -> str:
    return family.rstrip("0123456789")


def is_finish(family: str) -> bool:
    return kind(family).endswith("_done")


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
        self.start = {g.id: g.rec["start"] for g in self.games}
        self.last = max(self.start.values(), default=0)
        self.decisions: dict[str, list[Decision]] = defaultdict(list)
        self.at: dict[tuple, Decision] = {}
        self.fits: dict[tuple, Fit] = {}
        self.learned: dict[str, np.ndarray] = {}  # how much options differ, per family
        self.asked: Counter = Counter()  # games behind each decision, also when too few to fit
        self.trend: dict[tuple, dict] = {}
        self.lead: dict[tuple, np.ndarray] = {}
        self.slot_info: dict[tuple, list] = defaultdict(list)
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
        self.lead[key] = np.array([r.g.side[r.i] * r.g.g[max(r.g.at(t), 0)] for r, _, t in picks])  # team, thousand gold
        win = np.array([r.win for r, _, _ in picks])
        return Decision(key, family, label, win - chance, chance, [r.who for r, _, _ in picks], frozenset([OTHER]),
                        match=np.array([r.g.id for r, _, _ in picks]), skill=self.skill)

    def add(self, d: Decision | None):
        if d is not None:
            self.decisions[d.family].append(d); self.at[d.key] = d
            if d.key[0] in SECOND:
                self._watch_trend(d)
        return d

    def fit(self, *families: str):
        for family in families:
            ds = self.decisions[family]
            fits, self.learned[family] = fit_family(ds, shared=kind(family).removesuffix("_done") in SHARED)
            self.fits |= {d.key: f for d, f in zip(ds, fits)}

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

    def _watch_trend(self, d: Decision):
        """Do players move from one option to another during the patch? Then the page says so, and if another
        option leads by more than luck in the last days, that one is the common pick. The win comparison
        still uses all games: a week alone is too few."""
        t = np.array([self.start[m] for m in d.match]) / DAY
        lab = np.array([str(l) for l in d.label])
        now = t > self.last / DAY - config.TREND_DAYS
        if now.sum() < config.MIN_PICKS or t.std() == 0:
            return
        named = {str(l): l for l in d.label if l not in (OTHER, KEEP, DIFFER)}
        z = {}
        for s in named:
            y = lab == s
            if y.mean() < 1:
                z[s] = ((t - t.mean()) * (y - y.mean())).sum() / (t.std() * np.sqrt(y.mean() * (1 - y.mean()) * len(y)))
        if not z or max(map(abs, z.values())) < config.TREND_Z:
            return
        share = lambda m: {named[s]: float((lab[m] == s).mean()) for s in named}
        recent, early, whole = share(now), share(t < np.median(t)), share(t > 0)
        moved = {l: recent[l] - whole[l] for l in recent if abs(z.get(str(l), 0)) >= config.TREND_Z}
        if max(map(abs, moved.values())) < 0.10:
            return
        lead, old = max(recent, key=recent.get), max(whole, key=whole.get)
        n = now.sum()
        if any((recent[lead] - s) * n < np.sqrt((recent[lead] + s) * n) for l, s in recent.items() if l != lead):
            lead = old  # too close to call
        self.trend[d.key] = {"lead": lead, "moved": max(moved, key=lambda l: abs(moved[l])), "n": int(n),
                             "days": config.TREND_DAYS, "recent": recent, "early": early}

    # --- each part of a build -----------------------------------------------
    def _neutral_tiers(self) -> dict[str, int]:
        """dotaconstants lost the tier field, so read tiers off the earliest times each item is crafted."""
        times = defaultdict(list)
        for g in self.games:
            for p in g.rec["players"]:
                for t, k, _ in p["neutral"]:
                    if k:
                        times[k].append(t)
        return {k: max(tier for tier, start in TIER_FROM.items() if np.percentile(ts, 3) >= start - 5)
                for k, ts in times.items() if len(ts) >= 10}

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
            sets = [(r, s) for r in rows if (s := start_items(r))]
            cores = start_cores([s for _, s in sets], config.MIN_PICKS)
            self.add(self.decision(("start", h, pos), "start", [(r, c or DIFFER, 0) for (r, _), c in zip(sets, cores)]))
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
            self._max("max1", h, pos, [(r, m[0], 4, m[1]) for r in rows if (m := first_maxed(r))])
        self.fit("start", "boots", "boots_done", "talent", "artifact", "enchant", "max1", "max1_done")
        for h, pos in keys:
            first = self.recommend(("max1", h, pos)).get("pick")
            order = [(r, m) for r in self.rows[(h, pos)] if len(m := maxed(r)) >= 2 and m[0][0] == first]
            self._max("max2", h, pos, [(r, m[1][0], m[0][1], m[1][1]) for r, m in order])
        self.fit("max2", "max2_done")

    def _max(self, name, h, pos, picks):
        """picks: (row, ability, points spent when the choice opened, points when it was maxed)"""
        ok = [(r, a, r.p["lvl_t"][o - 1], r.p["lvl_t"][d - 1]) for r, a, o, d in picks if r.p["lvl_t"][d - 1] is not None]
        self.add(self.decision((name, h, pos), name, [(r, a, t) for r, a, t, _ in ok]))
        self.add(self.decision((name + "_done", h, pos), name + "_done", [(r, a, t) for r, a, _, t in ok]))

    def _boots(self, h, pos, rows):
        """Which boots, from the moment plain boots are bought (or 5:00) and from the finish."""
        done, pending = [], []
        for r in rows:
            plain = next((t for t, k in r.buys if k == "boots"), FIRST_ITEM_FROM)
            if first := first_boots(r):
                done.append((r, first[1], min(plain, first[0]), first[0]))
            elif r.g.dur > plain:
                pending.append((r, plain))
        options = [o for o, n in Counter(o for _, o, _, _ in done).items() if n >= config.MIN_OPTION]
        self.add(self.decision(("boots", h, pos), "boots", [(r, o, t) for r, o, t, _ in done]
                               + [(r, intended_boots(r, t, options), t) for r, t in pending]))
        self.add(self.decision(("boots_done", h, pos), "boots_done", [(r, o, t) for r, o, _, t in done]))

    def _step(self, key, slot, have):
        """Games at item step `slot`: those that own exactly the items above it. Letting one item differ would
        keep more games, but their next item often completes the odd one and is no answer for this build."""
        done, pending = [], []
        for r in self.rows[key]:
            m = r.majors
            if len(m) < slot - 1 or {k for _, k in m[:slot - 1]} != have:
                continue
            since = m[slot - 2][0] if slot > 1 else FIRST_ITEM_FROM
            if len(m) >= slot:
                t, k = m[slot - 1]
                done.append((r, k, min(since, t), t))
            elif r.g.dur > since:
                pending.append((r, since))
        return done, pending

    def item_order(self, keys):
        """Walk down the build while players agree. At a split the page shows the options, and the walk ends:
        what follows a minority pick is not a build."""
        path, alive = {k: [] for k in keys}, set(keys)
        for slot in range(1, SLOTS + 1):
            made = {}
            for key in sorted(alive):
                have = set(path[key])
                done, pending = self._step(key, slot, have)
                options = [o for o, n in Counter(o for _, o, _, _ in done).items() if n >= config.MIN_OPTION]
                guessed = [(r, intended(r, t, options), t) for r, t in pending]
                d = self.add(self.decision(("item", *key, slot), f"item{slot}", [(r, o, t) for r, o, t, _ in done] + guessed))
                if d:
                    self.add(self.decision(("item_done", *key, slot), f"item_done{slot}", [(r, o, t) for r, o, _, t in done]))
                    made[key] = dict(reached=len(done) + len(pending), finished=len(done),
                                     guessed=sum(o is not None for _, o, _ in guessed), picks=[(o, t) for _, o, _, t in done])
            if not made:
                break
            self.fit(f"item{slot}", f"item_done{slot}")
            for key in sorted(alive):
                rec = self.recommend(("item", *key, slot)) if key in made else None
                if rec:
                    self.slot_info[key].append((made[key], rec))
                if not rec or rec["status"] != "ok" or rec["split"]:
                    alive.discard(key)
                else:
                    path[key].append(rec["pick"])
        return path

    # --- verdicts -----------------------------------------------------------
    def judge(self, key) -> dict:
        """Take the most common pick unless another is better with 90% probability; then say how sure we are.

        Items, boots and maxing are scored twice. From when the choice opened, which includes the cost of
        saving up but is fooled when players change plan because of how the game goes. And from when it was
        finished, which cannot be fooled that way but ignores the saving. Every claim needs both.
        """
        f, two = self.fits.get(key), key[0] in SECOND
        g = self.fits.get((SECOND[key[0]], *key[1:])) if two else None
        none = {"status": "none", "n": self.asked[key] if f is None else int(f.n.sum()), "limit": "games"}
        if f is None or none["n"] < config.MIN_DECISIONS:
            return none
        named = [i for i, l in enumerate(f.labels) if l not in (OTHER, KEEP)]
        can = [i for i in named if f.labels[i] != DIFFER]
        enough = lambda i: f.n[i] >= config.MIN_PICKS and f.players[i] >= config.MIN_PLAYERS
        if not can or max(f.n[i] for i in can) < config.MIN_PICKS:
            keep = int(f.n[f.labels.index(KEEP)]) if KEEP in f.labels else 0
            return none | {"limit": "picks", "keep": keep, "keep_leads": keep > max([f.n[i] for i in can], default=0)}
        trend = self.trend.get(key)
        common = max(can, key=lambda i: f.n[i])
        if trend and trend["lead"] in f.labels and enough(f.labels.index(trend["lead"])):
            common = f.labels.index(trend["lead"])
        if not enough(common):
            return none | {"limit": "players"}
        in_g = {i: g.labels.index(l) for i, l in enumerate(f.labels) if l in g.labels} if g else {}

        def sure(i, j, x=0.0, view="both", alone=False, both=min):
            """Probability that i beats j by more than x: the lower of the two scorings. To claim that i does
            not, take the higher one (`both=max`)."""
            def p(fit, a, b):
                if not alone:
                    return fit.prob_above(fit.pair(a, b), x)
                m, s = fit.alone(fit.pair(a, b))
                return 1 - phi((x - m) / s)
            first = p(f, i, j)
            if not two or view == "opening":
                return first
            return both(first, p(g, in_g[i], in_g[j]) if i in in_g and j in in_g else 0.5)

        better = {i: sure(i, common) for i in can if i != common and enough(i)}
        pick = max(better, key=better.get) if better and max(better.values()) >= config.SWITCH_PROB else common
        rivals = [i for i in named if i != pick]
        tested = [i for i in rivals if enough(i)]
        beats = {i: sure(pick, i) for i in rivals}
        worst = min(beats, key=beats.get) if beats else None
        share = float(f.n[pick] / f.n.sum())
        lean = sure(pick, common, alone=True) if pick != common else None
        if tested and beats[worst] >= config.HIGH_PROB and all(sure(pick, i, alone=True) > 0.5 for i in tested):
            grade, reason = "high", "better"
        elif tested and beats[worst] >= config.SWITCH_PROB:
            grade, reason = "medium", "better"
        elif pick != common:
            grade, reason = "medium", "beats_common"
        elif not tested:
            grade, reason = "untested", "standard" if share >= 0.8 else "scattered"
        elif any(sure(i, pick) >= config.SWITCH_PROB for i in tested):
            grade, reason = "low", "worse"
        elif all(sure(i, pick, config.MUCH, alone=True, both=max) <= 1 - config.SWITCH_PROB for i in tested):
            grade, reason = "medium", "close"
        else:
            grade, reason = "low", "unclear"
        now = trend["recent"].get(f.labels[pick], 0.0) if trend else share
        rival = max(tested or rivals, key=lambda i: f.n[i], default=None)
        return {"status": "ok", "n": int(f.n.sum()), "pick": f.labels[pick], "common": f.labels[common], "share": share,
                "picks": int(f.n[pick]), "players": int(f.players[pick]), "grade": grade, "reason": reason,
                "p_best": beats[worst] if worst is not None else None,
                "strongest": f.labels[worst] if worst is not None else None, "tested": bool(tested), "switched": pick != common,
                "rival": None if rival is None else f.labels[rival],
                "beats": [(f.labels[i], f.labels[j]) for i in named for j in named if i != j and enough(i) and enough(j)
                          and DIFFER not in (f.labels[i], f.labels[j]) and sure(i, j) >= config.SWITCH_PROB],
                "opening": any(sure(i, common, view="opening") >= config.SWITCH_PROB for i in better),
                # no option leads: the page shows the choice, not one name
                "split": key[0] == "item" and reason in ("unclear", "close", "scattered", "worse") and now < 0.5,
                "borrowed": self._others(key, f.labels[pick], f.labels[common]) if lean is not None and lean < 0.8
                and key[0] in SHARED else None}, (f, g, in_g, pick, [i for i in can if enough(i)])

    def recommend(self, key) -> dict:
        got = self.judge(key)
        if isinstance(got, dict):
            return got
        out, (f, g, in_g, pick, able) = got
        shown = sorted((i for i, l in enumerate(f.labels) if l != OTHER), key=lambda i: -f.n[i])
        out["options"] = [self._option(f, g, i, in_g) for i in shown]
        out["order"] = self._order(f, pick, able)
        if key in self.trend:
            out["trend"] = self.trend[key]
        if key[0] == "artifact":
            n = int(f.n[f.labels.index(KEEP)]) if KEEP in f.labels else 0
            out["keep"] = {"n": n, "share": n / out["n"]} if n else None
        return out

    def _others(self, key, a, b) -> dict:
        """Games behind the same comparison on all other heroes in this position."""
        n = Counter(l for d in self.decisions[self.at[key].family] if d.key[2:] == key[2:] and d.key != key for l in d.label)
        return {"pick": n[a], "common": n[b]}

    @staticmethod
    def _option(f, g, i, in_g) -> dict:
        """Gain against the mix of other options. With two scorings: their average, and a range over both.
        `own_*` is the same without shrinkage."""
        views = [(f, i)] + ([(g, in_g[i])] if i in in_g and len(g.labels) > 1 else [])
        edge = [fit.mean(fit.versus_rest(j)) for fit, j in views]
        ends = [fit.interval(fit.versus_rest(j), config.CRED) for fit, j in views]
        own = [fit.alone(fit.versus_rest(j)) for fit, j in views]
        return {"id": f.labels[i], "n": int(f.n[i]), "share": float(f.n[i] / f.n.sum()), "players": int(f.players[i]),
                "edge": sum(edge) / len(edge), "lo": min(e[0] for e in ends), "hi": max(e[1] for e in ends),
                "own_lo": min(m - 1.645 * s for m, s in own), "own_hi": max(m + 1.645 * s for m, s in own),
                "open": edge[0] if g else None, "done": edge[1] if len(edge) > 1 else None}

    @staticmethod
    def _order(f, pick, able) -> list:
        """The pick, then the rest by popularity, but a clearly better option moves up. For artifacts the
        list ends where players rather keep the old one, given how rarely each artifact is offered."""
        order = [pick] + sorted((i for i in able if i != pick), key=lambda i: -f.n[i])
        for a in range(1, len(order) - 1):
            for b in range(len(order) - 1, a, -1):
                if f.prob_above(f.pair(order[b], order[b - 1])) >= config.SWITCH_PROB:
                    order[b - 1], order[b] = order[b], order[b - 1]
        if KEEP in f.labels:
            keep = f.n[f.labels.index(KEEP)]
            return [f.labels[i] for i in order if i == pick or f.n[i] * TAKE > keep] + [KEEP]
        return [f.labels[i] for i in order]

    def run(self) -> dict:
        keys = [k for k in self.commonly_played() if len(self.rows[k]) >= config.MIN_DECISIONS]
        self.prepare(keys)
        return self.item_order(keys)
