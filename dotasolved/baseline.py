"""How likely was the win anyway? P(win | gold lead, XP lead, own farm, draft, side, minute).

Every recommendation is judged on `result - P(win at the moment of the decision)`. An item
finished at minute 40 with a 15k lead gets no credit for a game that was already won, and it is
only compared with games that also reached minute 40, so long games do not flatter late items.

Predictions are cross-fitted: a match is always predicted by a model that never saw it.
"""
from __future__ import annotations

import numpy as np

KNOTS = np.array([0, 10, 20, 30, 40, 55], float)  # minutes
FOLDS = 5
MAX_ROWS = 700_000
HERO_SD = 0.12     # prior spread of hero strength in logits (about 3 points of win rate)
OFFSET_SD = (0.15, 0.10)  # hero-position level, and drift per 10 minutes


def expit(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ridge_logistic(X, y, penalty, offset=0.0, weight=None, steps=30):
    """Newton's method. `penalty` is a vector of prior precisions."""
    b = np.zeros(X.shape[1])
    weight = np.ones(len(y)) if weight is None else weight
    for _ in range(steps):
        p = expit(X @ b + offset)
        w = weight * p * (1 - p)
        grad = X.T @ (weight * (y - p)) - penalty * b
        H = (X * w[:, None]).T @ X + np.diag(penalty)
        step = np.linalg.solve(H, grad)
        b += step
        if np.abs(step).max() < 1e-6:
            break
    return b


def hats(t):
    """Piecewise-linear basis over game minutes."""
    t = np.clip(np.asarray(t, float), KNOTS[0], KNOTS[-1])
    return np.stack([np.interp(t, KNOTS, np.eye(len(KNOTS))[i]) for i in range(len(KNOTS))], 1)


def features(t, gold, xp, own, draft, side):
    """gold, xp, own in thousands, from the player's own team's point of view; side is +1/-1."""
    H = hats(t)
    return np.concatenate([H * gold[:, None], H * (np.sign(gold) * np.sqrt(np.abs(gold)))[:, None], H * xp[:, None],
                           H * own[:, None], H * draft[:, None], H * side[:, None]], 1)


class Game:
    """Array view of one normalised match, with state lookups at any second."""

    def __init__(self, rec: dict):
        self.rec, self.id, self.dur, self.win = rec, rec["id"], rec["dur"], rec["win"]
        n = min([len(rec["t"]), len(rec["gadv"]), len(rec["xadv"])] + [len(p["gold"]) for p in rec["players"]])
        self.t = np.array(rec["t"][:n], float)
        self.g = np.array(rec["gadv"][:n], float) / 1000
        self.x = np.array(rec["xadv"][:n], float) / 1000
        self.gold = np.array([p["gold"][:n] for p in rec["players"]], float) / 1000
        self.side = np.array([1.0 if p["rad"] else -1.0 for p in rec["players"]])
        self.pos = np.array([p["pos"] for p in rec["players"]])

    def at(self, sec) -> int:
        """Last sample at or before `sec`; -1 before the first one. Never looks ahead."""
        return int(np.searchsorted(self.t, sec, side="right")) - 1


class Baseline:
    def __init__(self, games: list[Game], hero_ids: list[int], seed: int = 0):
        self.col = {h: i for i, h in enumerate(hero_ids)}
        self.games = games
        self._farm_table(games)
        fold = np.array([g.id % FOLDS for g in games])
        D = np.zeros((len(games), len(hero_ids)))
        for i, g in enumerate(games):
            for p in g.rec["players"]:
                D[i, self.col[p["h"]]] += 1 if p["rad"] else -1
        y = np.array([g.win for g in games], float)
        pen = np.full(len(hero_ids), HERO_SD ** -2)
        self.hero = [ridge_logistic(D[fold != k], y[fold != k], pen) for k in range(FOLDS)]
        self.draft = {g.id: float(D[i] @ self.hero[fold[i]]) for i, g in enumerate(games)}
        rows = self._grid(games, seed)
        X, yy, ff, _ = rows
        pen = np.full(X.shape[1], 1.0)
        self.beta = [ridge_logistic(X[ff != k], yy[ff != k], pen) for k in range(FOLDS)]
        self.offset: dict[tuple[int, int], tuple[float, float]] = {}
        z = np.einsum("ij,ij->i", X, np.array(self.beta)[ff])
        self._hero_offsets(rows[3], z, yy)
        self.check = calibration(expit(z), yy, rows[3][:, 2])

    def _farm_table(self, games):
        """Average gold earned by position and minute, to say whether this player is ahead or behind."""
        top = 120
        s, n = np.zeros((6, top)), np.zeros((6, top))
        for g in games:
            m = np.clip((g.t // 60).astype(int), 0, top - 1)
            for i, pos in enumerate(g.pos):
                np.add.at(s[pos], m, g.gold[i]); np.add.at(n[pos], m, 1)
        self.farm = np.zeros((6, top))
        for pos in range(1, 6):
            ok = n[pos] >= 20
            if ok.any():
                self.farm[pos] = np.interp(np.arange(top), np.arange(top)[ok], s[pos][ok] / n[pos][ok])

    def _own(self, g: Game, i: int, k: int) -> float:
        return g.gold[i, k] - self.farm[g.pos[i], min(max(int(g.t[k] // 60), 0), self.farm.shape[1] - 1)]

    def _grid(self, games, seed):
        """Every second minute of every player's game, thinned if there are too many rows."""
        rng = np.random.default_rng(seed)
        T, G, X, O, D, S, Y, F, K = ([] for _ in range(9))
        for g in games:
            ks = np.arange(rng.integers(2), len(g.t), 2)
            ks = ks[(g.t[ks] >= 0) & (g.t[ks] < g.dur - 30)]
            if not len(ks):
                continue
            mins = np.clip((g.t[ks] // 60).astype(int), 0, self.farm.shape[1] - 1)
            for i, p in enumerate(g.rec["players"]):
                s = g.side[i]
                T.append(g.t[ks] / 60); G.append(s * g.g[ks]); X.append(s * g.x[ks])
                O.append(g.gold[i, ks] - self.farm[g.pos[i], mins])
                m = len(ks)
                D.append(np.full(m, s * self.draft[g.id])); S.append(np.full(m, s))
                Y.append(np.full(m, float(g.win == (s > 0)))); F.append(np.full(m, g.id % FOLDS))
                K.append(np.stack([np.full(m, p["h"]), np.full(m, p["pos"]), g.t[ks] / 60, np.full(m, 1 / m)], 1))
        cat = np.concatenate
        A = features(cat(T), cat(G), cat(X), cat(O), cat(D), cat(S))
        y, f, k = cat(Y), cat(F).astype(int), cat(K)
        if len(y) > MAX_ROWS:
            keep = rng.choice(len(y), MAX_ROWS, replace=False)
            k = k[keep]; k[:, 3] *= len(y) / MAX_ROWS
            return A[keep], y[keep], f[keep], k
        return A, y, f, k

    def _hero_offsets(self, key, z, y):
        """Some heroes win more, or later, than the lead suggests. One level and one drift per hero and
        position, shrunk to zero. Each game counts once however long it lasted."""
        ids = (key[:, 0] * 10 + key[:, 1]).astype(int)
        order = np.argsort(ids, kind="stable")
        cuts = np.flatnonzero(np.diff(ids[order])) + 1
        pen = np.array([OFFSET_SD[0] ** -2, OFFSET_SD[1] ** -2])
        for idx in np.split(order, cuts):
            X = np.stack([np.ones(len(idx)), (key[idx, 2] - 20) / 10], 1)
            a, b = ridge_logistic(X, y[idx], pen, offset=z[idx], weight=key[idx, 3])
            self.offset[(int(key[idx[0], 0]), int(key[idx[0], 1]))] = (a, b)

    def predict(self, g: Game, i: int, sec: float) -> float:
        """Win chance of player i's team at `sec`, using only what was known by then."""
        return float(self.predict_many([(g, i, sec)])[0])

    def predict_many(self, asks: list[tuple[Game, int, float]]) -> np.ndarray:
        state = np.zeros((len(asks), 8))  # minute, gold, xp, own, draft, side, level, drift
        for row, (g, i, sec) in zip(state, asks):
            k, s = g.at(sec), g.side[i]
            if k >= 0 and sec > 0:
                row[1:4] = s * g.g[k], s * g.x[k], self._own(g, i, k)
            row[0], row[4], row[5] = max(sec, 0) / 60, s * self.draft[g.id], s
            row[6:] = self.offset.get((g.rec["players"][i]["h"], int(g.pos[i])), (0.0, 0.0))
        t = state[:, 0]
        beta = np.array(self.beta)[[g.id % FOLDS for g, _, _ in asks]]
        return expit((features(t, *state[:, 1:6].T) * beta).sum(1) + state[:, 6] + state[:, 7] * (t - 20) / 10)


def calibration(p, y, minute) -> dict:
    """Out-of-fold check that '70%' really wins 70% of the time."""
    bins = np.clip((p * 10).astype(int), 0, 9)
    table = [{"predicted": float(p[bins == b].mean()), "actual": float(y[bins == b].mean()), "n": int((bins == b).sum())}
             for b in range(10) if (bins == b).sum() >= 50]
    by_minute = []
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 200)):
        m = (minute >= lo) & (minute < hi)
        if m.sum() >= 50:
            by_minute.append({"from": lo, "brier": float(((p[m] - y[m]) ** 2).mean()), "n": int(m.sum())})
    return {"brier": float(((p - y) ** 2).mean()), "bins": table, "minutes": by_minute}
