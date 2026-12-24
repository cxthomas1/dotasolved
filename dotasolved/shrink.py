"""Compare the options at one decision, honestly.

Model for a decision with options i = 1..K (say, the first big item on Juggernaut 1):
    mean residual of option i  ~  Normal(mu + effect_i, se_i^2)
    effect_i                   ~  Normal(prior_i, prior_var_i + tau^2)
`mu` is free, so only differences between options matter. `tau`, how much options of this kind
really differ, is learned from all heroes at once and averaged over rather than fixed. With few
games or a small tau, estimates are pulled to "no difference": that is the small-sample
correction, and it also covers looking at thousands of comparisons.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import erf, sqrt

import numpy as np

TAUS = np.array([0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08])
TAU_SCALE = 0.03  # half-normal prior: true differences above 6 points of win rate are rare
FLAT = 1.0        # variance of mu: effectively unknown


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
    prior: dict = field(default_factory=dict)  # label -> (mean, variance)
    match: np.ndarray | None = None
    skill: float = 0.10  # how much players' real strength differs beyond the model, in win chance

    def part(self, keep: np.ndarray) -> "Decision":
        """The same decision, seen in some of its games only."""
        pick = lambda v: [x for x, k in zip(v, keep) if k]
        return replace(self, label=pick(self.label), resid=self.resid[keep], chance=self.chance[keep],
                       player=pick(self.player), match=self.match[keep])

    def summary(self):
        labels = sorted(set(self.label), key=lambda l: (-self.label.count(l), str(l)))
        lab, who = np.array([labels.index(l) for l in self.label]), np.array([str(p) for p in self.player])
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


def _posterior(mean, se2, m0, v0, tau):
    K = len(mean)
    P = np.diag(v0 + tau ** 2)
    S = P + FLAT * np.ones((K, K)) + np.diag(se2)
    A = np.linalg.solve(S, P).T
    d = mean - m0
    sign, logdet = np.linalg.slogdet(S)
    return m0 + A @ d, P - A @ P, -0.5 * (logdet + d @ np.linalg.solve(S, d))


@dataclass
class Fit:
    labels: list
    n: np.ndarray
    raw: np.ndarray
    parts: list  # (weight, mean vector, covariance) per tau
    players: np.ndarray

    def linear(self, a) -> tuple[float, float, float, float, float]:
        """mean, sd, P(>0) and the central interval's half-width factor for a combination of effects."""
        a = np.asarray(a, float)
        ms = np.array([a @ m for _, m, _ in self.parts])
        ss = np.sqrt(np.maximum([a @ C @ a for _, _, C in self.parts], 1e-12))
        w = np.array([w for w, _, _ in self.parts])
        mean = float(w @ ms)
        sd = float(np.sqrt(w @ (ss ** 2 + ms ** 2) - mean ** 2))
        return mean, sd, ms, ss, w

    def prob_above(self, a, x=0.0) -> float:
        _, _, ms, ss, w = self.linear(a)
        return float(sum(wi * (1 - phi((x - m) / s)) for wi, m, s in zip(w, ms, ss)))

    def interval(self, a, level) -> tuple[float, float]:
        _, _, ms, ss, w = self.linear(a)
        parts = [(float(wi), float(m), float(s)) for wi, m, s in zip(w, ms, ss)]

        def q(target):
            lo, hi = -1.0, 1.0
            while hi - lo > 1e-5:
                mid = (lo + hi) / 2
                if sum(wi * phi((mid - m) / s) for wi, m, s in parts) < target:
                    lo = mid
                else:
                    hi = mid
            return (lo + hi) / 2
        return q((1 - level) / 2), q((1 + level) / 2)

    def pair(self, i, j):
        a = np.zeros(len(self.labels)); a[i], a[j] = 1, -1
        return a

    def versus_rest(self, i):
        """Option i against the mix of other options people really picked."""
        a = -self.n / max(self.n.sum() - self.n[i], 1)
        a = a.astype(float); a[i] = 1.0
        return a


def tau_weights(summaries) -> np.ndarray:
    """Posterior weight of each tau, from every decision in the family."""
    ll = np.zeros(len(TAUS))
    for _, _, mean, se2, m0, v0 in summaries:
        if len(mean) > 1:
            ll += [_posterior(mean, se2, m0, v0, t)[2] for t in TAUS]
    grid = np.gradient(TAUS)
    ll += -0.5 * (TAUS / TAU_SCALE) ** 2 + np.log(grid)
    w = np.exp(ll - ll.max())
    return w / w.sum()


def fit_family(decisions: list[Decision], w: np.ndarray | None = None) -> tuple[list[Fit], np.ndarray]:
    """Fit every decision of one kind. `w` reuses tau weights learned elsewhere instead of learning them."""
    rows, people = [], []
    for d in decisions:
        labels, n, mean, se2, who = d.summary()
        people.append(who)
        pr = [d.prior.get(l, (0.0, 0.0)) for l in labels]
        rows.append((labels, n, mean, se2, np.array([p[0] for p in pr]), np.array([p[1] for p in pr])))
    w = tau_weights(rows) if w is None else w
    fits = []
    for (labels, n, mean, se2, m0, v0), who in zip(rows, people):
        parts = [(wi, *_posterior(mean, se2, m0, v0, t)[:2]) for wi, t in zip(w, TAUS) if wi > 1e-6]
        s = sum(p[0] for p in parts)
        fits.append(Fit(labels, n, mean, [(wi / s, m, C) for wi, m, C in parts], who))
    return fits, w
