"""Checks on the method itself. All of them are printed on the page."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace

import numpy as np

from . import config
from .builds import DIFFER, KEEP, OTHER, SECOND, SHARED, Engine, is_finish, kind
from .shrink import ACROSS, fit_family

NAMES = {"start": "starts", "boots": "boots", "max1": "abilities", "max2": "abilities", "talent": "talents",
         "artifact": "artifacts", "enchant": "enchantments"}


def group(d) -> str:
    return ("first item" if d.key[3] == 1 else "later items") if d.key[0] == "item" else NAMES[d.key[0]]


def _choices(e: Engine):
    return [d for fam, ds in e.decisions.items() if not is_finish(fam) for d in ds]


def _finish(e: Engine, d):
    return e.at.get((SECOND[d.key[0]], *d.key[1:])) if d.key[0] in SECOND else None


def _refit(e: Engine, ds, learned=None):
    """Fit a changed set of decisions, family by family. Shared item effects are worked out from this set."""
    by = defaultdict(list)
    for d in ds:
        by[d.family].append(d)
    fits = {}
    for fam, same in by.items():
        shared = kind(fam).removesuffix("_done") in SHARED
        for d, f in zip(same, fit_family(same, (learned or e.learned)[fam], shared)[0]):
            fits[d.key] = f
    return fits


def _shuffled(e: Engine, rng) -> dict:
    """Every decision with its picks dealt out at random, the same way in both scorings."""
    out = {}
    for d in _choices(e):
        fake = out[d.key] = replace(d, label=[d.label[i] for i in rng.permutation(len(d.label))])
        if g := _finish(e, d):
            new = dict(zip(d.match, fake.label))
            out[g.key] = replace(g, label=[new[m] for m in g.match])
    return out


def _verdicts(e: Engine, fits: dict, keys) -> list[dict]:
    real, e.fits = e.fits, fits
    try:
        return [got[0] if isinstance(got := e.judge(k), tuple) else got for k in keys]
    finally:
        e.fits = real


def placebo(e: Engine, rounds=30, seed=7) -> dict:
    """Shuffle who picked what inside every decision and grade again. Real gains vanish, also those shared
    between heroes, so whatever is still called better is a false alarm. How much options can differ stays as
    learned from the real picks; relearning that from shuffled ones would flatter the method."""
    rng, keys = np.random.default_rng(seed), [d.key for d in _choices(e)]
    count = lambda rs: Counter({"decisions": sum(r["status"] == "ok" for r in rs), "switched": sum(r.get("switched", False) for r in rs),
                                "high": sum(r.get("grade") == "high" for r in rs),
                                # clear differences between two options, beside those that decide the pick
                                "pairs": sum(b != [r["pick"], r["common"]] for r in rs for b in map(list, r.get("beats", [])))})
    luck = sum((count(_verdicts(e, _refit(e, _shuffled(e, rng).values()), keys)) for _ in range(rounds)), Counter())
    seen = count(_verdicts(e, e.fits, keys))
    return {"rounds": rounds, "decisions": seen["decisions"], "switched": luck["switched"] / rounds, "high": luck["high"] / rounds, "pairs": luck["pairs"] / rounds,
            "real_switched": seen["switched"], "real_high": seen["high"], "real_pairs": seen["pairs"]}


def power(e: Engine, gains=(0.05, 0.10), rounds=2, seed=11) -> dict:
    """Shuffle, then turn losses into wins for the second most common option until it is really better by
    `gain`, for this one hero and position. How often does the method recommend it? This says how much a
    "nothing is better" is worth. A gain that all heroes share is easier to find for items and neutral items."""
    rng, found, tried = np.random.default_rng(seed), Counter(), Counter()
    for _ in range(rounds):
        fake, near = _shuffled(e, rng), defaultdict(list)
        for x in fake.values():
            if x.key[0] in ACROSS:
                near[x.key[0], x.key[1], x.key[3:]].append(x)
        kin = lambda x: [y for y in near.get((x.key[0], x.key[1], x.key[3:]), []) if y.key != x.key]
        for d in _choices(e):
            n = Counter(l for l in d.label if l not in (OTHER, KEEP, DIFFER)).most_common(2)
            if len(d.label) < config.MIN_DECISIONS or len(n) < 2 or n[1][1] < config.MIN_PICKS:
                continue
            option, focus = n[1][0], len(d.label) >= 400
            for gain in gains:
                pair = [_plant(fake[d.key], option, gain, rng)]
                if g := _finish(e, d):
                    won = set(d.match[pair[0].resid != fake[d.key].resid])
                    g = fake[g.key]
                    pair.append(replace(g, resid=g.resid + np.array([m in won for m in g.match])))
                got = _verdicts(e, _refit(e, pair + [x for p in pair for x in kin(p)]), [d.key])[0]
                if got["status"] == "ok" and got["common"] != option:  # in a tie or a trend it is the common pick already
                    for name in {group(d), "all"}:
                        tried[name, gain, focus] += 1; found[name, gain, focus] += got["pick"] == option
    out = {}
    for name in dict.fromkeys(k[0] for k in tried):
        out[name] = {}
        for big in (False, True):
            cell = {f"{100 * g:.0f}": round(found[name, g, big] / tried[name, g, big], 3) for g in gains if tried[name, g, big] >= 10}
            out[name]["many" if big else "few"] = cell | {"n": tried[name, gains[0], big]}
    return out


def _plant(d, option, gain, rng):
    m = np.array([l == option for l in d.label])
    lost = m & (d.resid < 0)
    flip = lost & (rng.random(len(m)) < min(1.0, gain * m.sum() / max(lost.sum(), 1)))
    return replace(d, resid=d.resid + flip)


def replicate(e: Engine, splits=6, seed=3) -> dict:
    """Find the best-looking option at each decision in half the matches, then look at it in the other half.

    Everything is learned in the first half only. If the method is honest, the gain it promises is about the
    gain that shows up in matches it did not use. Printed per kind of decision, averaged over random halves.
    `luck` is what the method promises on shuffled picks, where nothing is better: only what is promised and
    seen above that is evidence.
    """
    out, rng = _halves(e, splits, seed), np.random.default_rng(seed)
    if not out:
        return out
    fakes = []
    for k in range(3):
        fake, by = copy(e), defaultdict(list)
        for d in _shuffled(e, rng).values():
            by[d.family].append(d)
        fake.decisions = by
        fakes.append(_halves(fake, 2, seed + k))
    return {name: v | {"luck": float(np.mean([f[name]["promised"] for f in fakes if name in f] or [0]))} for name, v in out.items()}


def _halves(e: Engine, splits, seed) -> dict:
    ids, rng = np.array(sorted(e.start)), np.random.default_rng(seed)
    half_n, rows = config.MIN_PICKS // 2, defaultdict(list)
    for _ in range(splits):
        half = set(rng.permutation(ids)[:len(ids) // 2].tolist())
        by = defaultdict(list)
        for d in _choices(e):
            a = np.array([m in half for m in d.match])
            if min(a.sum(), (~a).sum()) >= config.MIN_DECISIONS:
                by[d.family].append((d.part(a), d.part(~a)))
        one = defaultdict(list)
        for fam, pairs in by.items():
            fits, _ = fit_family([p[0] for p in pairs], None, kind(fam) in SHARED)
            for (_, rest), f in zip(pairs, fits):
                lab = np.array([str(l) for l in rest.label])
                able = [i for i, l in enumerate(f.labels) if l not in (OTHER, KEEP, DIFFER) and f.n[i] >= half_n
                        and half_n <= (lab == str(l)).sum() < len(lab)]
                if not able:
                    continue
                edge = {i: f.mean(f.versus_rest(i)) for i in able}
                best = max(edge, key=edge.get)
                m, v = lab == str(f.labels[best]), rest.chance * (1 - rest.chance)
                var = v[m].sum() / m.sum() ** 2 + v[~m].sum() / (~m).sum() ** 2
                one[group(rest)].append((edge[best], rest.resid[m].mean() - rest.resid[~m].mean(), var))
        for name, xs in [*one.items(), ("all", [x for v in one.values() for x in v])]:
            if xs:
                p, s, var = np.array(xs).T
                rows[name].append((len(xs), np.average(p, weights=1 / var), np.average(s, weights=1 / var), (1 / var).sum() ** -0.5))
    out = {}
    for name, xs in rows.items():
        n, p, s, se = np.array(xs).mean(0)
        out[name] = {"n": int(n), "promised": float(p), "seen": float(s), "se": float(se)}
    return out
