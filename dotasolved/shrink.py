"""Compare the options at one decision, honestly.

Model for a decision with options i = 1..K (say, the first big item on Juggernaut 1):
    mean residual of option i  ~  Normal(mu + effect_i, se_i^2)
`mu` is free, so only differences between options matter. Two kinds of decision:

* Own (starts, boots, abilities, talents): effect_i ~ Normal(0, tau^2). Every decision has its own tau.
  How common each size of tau is, starts from GUESS and is updated from all heroes. Most choices hardly
  matter and a few matter a lot, and this lets those few through. For talents and the first ability to
  max, one hero's positions are fitted together: a talent that is good for him as a mid is probably good
  for him as a carry too (correlation ALIKE).
* Shared (items, neutral items): effect_i = item_i + hero_i. The first part is common to all heroes in the
  position, the second is this hero's own. Both sizes are learned together and averaged over.

With few games, estimates are pulled to "no difference". That is the small-sample correction, and it also
covers looking at thousands of comparisons. `Fit.alone` gives the answer without it.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import erf, sqrt

import numpy as np

TAUS = np.array([0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.12])
GUESS = np.array([0.30, 0.15, 0.15, 0.15, 0.15, 0.07, 0.03])  # how common each tau is, before seeing data
GUESS_WEIGHT = 20  # counts as this many decisions
HERO = np.array([0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08])
ITEM = np.array([0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03])
HERO_SCALE, ITEM_SCALE = 0.03, 0.02  # half-normal priors: large true differences are rare
ALIKE = 0.8
ACROSS = ("talent", "max1", "max1_done")  # kinds where a hero's positions inform each other
FLAT = 1.0  # variance of mu: effectively unknown


def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


@dataclass
class Decision:
    """Observations at one decision: which option, residual, win chance before, who played."""
    key: tuple
    family: str
    label: list
    resid: np.ndarray
    chance: np.ndarray
    player: list
    pooled: frozenset = frozenset()  # labels that are leftovers, never recommended
    match: np.ndarray | None = None
    skill: float = 0.10  # how much players' real strength differs beyond the model, in win chance

    def part(self, keep: np.ndarray) -> "Decision":
        """The same decision, seen in some of its games only."""
        pick = lambda v: [x for x, k in zip(v, keep) if k]
        return replace(self, label=pick(self.label), resid=self.resid[keep], chance=self.chance[keep],
                       player=pick(self.player), match=self.match[keep])

    def summary(self):
        count = defaultdict(int)
        for l in self.label:
            count[l] += 1
        labels = sorted(count, key=lambda l: (-count[l], str(l)))
        at = {l: k for k, l in enumerate(labels)}
        lab, who = np.array([at[l] for l in self.label]), np.array([str(p) for p in self.player])
        n, mean, se2, people = [], [], [], []
        for k in range(len(labels)):
            m = lab == k
            r, c = self.resid[m], self.chance[m]
            n.append(int(m.sum())); mean.append(r.mean())
            model = (c * (1 - c)).sum() / m.sum() ** 2
            _, games = np.unique(who[m], return_counts=True)
            # One player's games share that player's strength, so they count for less than separate ones.
            shared = self.skill ** 2 * (games * (games - 1)).sum() / m.sum() ** 2
            se2.append(max(model + shared, 1e-5)); people.append(len(games))
        return labels, np.array(n), np.array(mean), np.array(se2), np.array(people)


@dataclass
class Fit:
    labels: list
    n: np.ndarray
    raw: np.ndarray
    se2: np.ndarray
    players: np.ndarray
    parts: list  # (weight, mean vector, covariance) per setting of the sizes

    def _mix(self, a):
        a = np.asarray(a, float)
        return [(float(w), float(a @ m), float(np.sqrt(max(a @ C @ a, 1e-12)))) for w, m, C in self.parts]

    def mean(self, a) -> float:
        return sum(w * m for w, m, _ in self._mix(a))

    def prob_above(self, a, x=0.0) -> float:
        return sum(w * (1 - phi((x - m) / s)) for w, m, s in self._mix(a))

    def interval(self, a, level) -> tuple[float, float]:
        mix = self._mix(a)

        def q(target):
            lo, hi = -1.0, 1.0
            while hi - lo > 1e-5:
                mid = (lo + hi) / 2
                if sum(w * phi((mid - m) / s) for w, m, s in mix) < target:
                    lo = mid
                else:
                    hi = mid
            return (lo + hi) / 2
        return q((1 - level) / 2), q((1 + level) / 2)

    def alone(self, a) -> tuple[float, float]:
        """Mean and standard error from these games only, without any shrinkage."""
        a = np.asarray(a, float)
        return float(a @ self.raw), float(np.sqrt(a ** 2 @ self.se2))

    def pair(self, i, j):
        a = np.zeros(len(self.labels)); a[i], a[j] = 1, -1
        return a

    def versus_rest(self, i):
        """Option i against the mix of other options people really picked."""
        a = -self.n / max(self.n.sum() - self.n[i], 1)
        a = a.astype(float); a[i] = 1.0
        return a


def _own(rows, groups, leftovers, learned):
    """Every group of decisions has its own tau; `learned` is how common each tau is. A group is one
    decision, or the same decision in several positions of one hero."""
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    members, post = list(members.values()), [None] * len(rows)
    ll = np.zeros((len(members), len(TAUS)))
    for r, ix in enumerate(members):
        labels, mean, se2 = ([x for i in ix for x in rows[i][k]] for k in (0, 2, 3))
        where = np.repeat(np.arange(len(ix)), [len(rows[i][0]) for i in ix])
        mean, same = np.array(mean), where[:, None] == where
        like_ = np.array([[a == b and a not in leftovers for b in labels] for a in labels])
        R = np.where(same, np.eye(len(labels)), ALIKE * like_)
        per = []
        for t, tau in enumerate(TAUS):
            G, S = tau ** 2 * R, tau ** 2 * R + FLAT * same + np.diag(se2)
            Si = np.linalg.inv(S)
            per.append((G @ Si @ mean, G - G @ Si @ G))
            if len(labels) > len(ix):
                ll[r, t] = -0.5 * (np.linalg.slogdet(S)[1] + mean @ Si @ mean)
        for k, i in enumerate(ix):
            at = np.flatnonzero(where == k)
            post[i] = r, [(m[at], C[np.ix_(at, at)]) for m, C in per]
    like = np.exp(ll - ll.max(1, keepdims=True)) if len(rows) else ll
    if learned is None:
        learned = GUESS
        for _ in range(200):
            r = like * learned
            new = (r / r.sum(1, keepdims=True)).sum(0) + GUESS_WEIGHT * GUESS if len(rows) else GUESS
            new = new / new.sum()
            done, learned = np.abs(new - learned).max() < 1e-6, new
            if done:
                break
    w = like * learned
    w = w / w.sum(1, keepdims=True)
    return [[(wi, m, C) for wi, (m, C) in zip(w[r], per)] for r, per in post], learned


def _shared(rows, groups, leftovers, learned):
    """effect = item-wide part + hero's own part. `learned` is a weight per (item size, hero size)."""
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    ll, item_part, prep = np.zeros((len(ITEM), len(HERO))), {}, {}
    for g, ix in members.items():
        names = sorted({l for i in ix for l in rows[i][0]} - leftovers, key=str)
        col, L = {l: j for j, l in enumerate(names)}, len(names)
        for b, tau in enumerate(HERO):
            A, v, c, pre = np.zeros((L, L)), np.zeros(L), 0.0, []
            for i in ix:
                labels, _, mean, se2, _ = rows[i]
                S = np.diag(se2 + tau ** 2) + FLAT
                Si, Z = np.linalg.inv(S), np.zeros((len(labels), L))
                for k, l in enumerate(labels):
                    if l in col:
                        Z[k, col[l]] = 1
                A += Z.T @ Si @ Z; v += Z.T @ Si @ mean
                c += np.linalg.slogdet(S)[1] + mean @ Si @ mean
                pre.append((i, Z, Si, mean))
            prep[g, b] = pre
            for a, s in enumerate(ITEM):
                M = np.eye(L) + s * s * A
                V = s * s * np.linalg.inv(M)
                V = (V + V.T) / 2
                ll[a, b] -= 0.5 * (c + np.linalg.slogdet(M)[1] - v @ V @ v)
                item_part[g, a, b] = V, V @ v
    if learned is None:
        lp = ll + np.log(np.gradient(HERO)) - 0.5 * (HERO / HERO_SCALE) ** 2
        lp += (np.log(np.gradient(ITEM)) - 0.5 * (ITEM / ITEM_SCALE) ** 2)[:, None]
        learned = np.exp(lp - lp.max())
        learned = learned / learned.sum()
    parts = [[] for _ in rows]
    for a, b in np.argwhere(learned >= 1e-3):
        tau2 = HERO[b] ** 2
        for g in members:
            V, m = item_part[g, a, b]
            for i, Z, Si, mean in prep[g, b]:
                R = (np.eye(len(mean)) - tau2 * Si) @ Z
                parts[i].append((learned[a, b], Z @ m + tau2 * Si @ (mean - Z @ m),
                                 tau2 * np.eye(len(mean)) - tau2 ** 2 * Si + R @ V @ R.T))
    return [[(w / sum(p[0] for p in ps), m, C) for w, m, C in ps] for ps in parts], learned


def fit_family(decisions: list[Decision], learned: np.ndarray | None = None, shared: bool = False):
    """Fit every decision of one kind. `learned` reuses sizes found elsewhere instead of learning them."""
    rows, leftovers = [d.summary() for d in decisions], {l for d in decisions for l in d.pooled}
    if shared:
        parts, learned = _shared(rows, [d.key[2:] for d in decisions], leftovers, learned)
    else:
        # keys are (kind, hero, position, ...)
        groups = [(d.key[1], *d.key[3:]) if d.key[0] in ACROSS else d.key for d in decisions]
        parts, learned = _own(rows, groups, leftovers, learned)
    return [Fit(l, n, m, se2, who, p) for (l, n, m, se2, who), p in zip(rows, parts)], learned
