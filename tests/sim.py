"""Simulated matches with known item effects. Used only by the tests, never by the page."""
import numpy as np

from dotasolved.constants import load

ITEMS = load()["items"]
ID = {k: v["id"] for k, v in ITEMS.items()}
HERO, POS = 1, 1  # Anti-Mage, position 1, is the hero with planted effects

# first big item: (cost, extra team gold per minute once finished, how much a lead attracts buyers)
FIRST = {"bfury": (3900, 0.0, 0.0),      # plain
         "radiance": (4700, 0.0, 1.6),   # worthless luxury, bought when ahead
         "maelstrom": (2950, 0.05, -0.3)}  # really good, bought a little more when behind


def simulate(n, seed=0, effects=True, randomised=False, replan=0.0):
    """`replan`: share of players who, after a 2,000 gold swing while saving up, change to the greedy item
    (Radiance, when it went well) or the cheap one (Maelstrom, when it went badly)."""
    rng = np.random.default_rng(seed)
    heroes = [h for h in map(int, load()["heroes"]) if h != HERO][:40]
    out = []
    names = list(FIRST)
    for m in range(n):
        dur = int(np.clip(rng.normal(38, 8), 18, 65))
        others = rng.permutation(heroes)[:9]
        side = 1 if rng.random() < 0.5 else -1
        lead = np.zeros(dur + 1)
        own = np.zeros((10, dur + 1))
        rate = np.array([.62, .55, .48, .33, .28] * 2) * rng.normal(1, .08, 10)
        me = 0 if side == 1 else 5
        choice, done, flexible, opened = None, None, rng.random() < replan, 0.0
        for t in range(1, dur + 1):
            mine = side * lead[t - 1]
            if t == 5:
                u = np.array([FIRST[k][2] * (0 if randomised else mine) for k in names]) + np.array([.6, 0, 0])
                p = np.exp(u - u.max()); choice, opened = names[rng.choice(3, p=p / p.sum())], mine
            drift = 0.0
            if choice and done is None and flexible and abs(mine - opened) > 2:
                choice, flexible = "radiance" if mine > opened else "maelstrom", False
            if choice and done is None and own[me, t - 1] >= 1.0 + FIRST[choice][0] / 1000:
                done = t
            if done and effects:
                drift = FIRST[choice][1] * side
            lead[t] = lead[t - 1] + rng.normal(drift, 0.75 + 0.02 * t)
            share = np.repeat([1, -1], 5) * (lead[t] - lead[t - 1]) / 10
            own[:, t] = np.maximum(own[:, t - 1], own[:, t - 1] + rate * (1 + t / 60) + share)
        win = int(lead[-1] + rng.normal(0, 3) > 0)
        ps = []
        for i in range(10):
            h = HERO if i == me else int(others[i - (i > me)])
            buys = [[-60, ID["tango"]], [-60, ID["branches"]]]
            if i == me:
                if done:
                    buys.append([done * 60, ID[choice]])
                elif choice:  # part-way there
                    buys += [[60 * (dur - 1), ID[k]] for k in ITEMS[choice]["parts"][:1]]
            ps.append({"h": h, "pos": i % 5 + 1, "rad": int(i < 5), "acc": int(rng.integers(1e9)), "lvl": 18,
                       "buys": buys, "gold": [int(1000 * v) for v in own[i]], "xp": [500 * k for k in range(dur + 1)],
                       "skills": [], "neutral": [], "lvl_t": [30 * k for k in range(18)] + [None] * 12})
        out.append({"id": m, "start": 0, "dur": dur * 60, "win": win, "rank": 80, "t": [60 * k for k in range(dur + 1)],
                    "choice": choice, "gadv": [int(1000 * v) for v in lead], "xadv": [int(500 * v) for v in lead], "players": ps})
    return out


def win_rate(records, by):
    """by='choice': everyone who set out to buy it. by='bought': only finished items, as sites report it."""
    w = {k: [] for k in FIRST}
    for r in records:
        for p in r["players"]:
            if p["h"] == HERO:
                for k in FIRST:
                    if r["choice"] == k if by == "choice" else any(b[1] == ID[k] for b in p["buys"]):
                        w[k].append(r["win"] == p["rad"])
    return {k: float(np.mean(v)) for k, v in w.items()}
