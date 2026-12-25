"""What one hero did in one match: purchases, item steps, starting set, ability order."""
from __future__ import annotations

from collections import Counter

from .baseline import Game
from .constants import BOOTS, EXTRAS, item_class, load

SAME_TRIP = 60            # a part finished this shortly before its upgrade was bought together with it
SET_BUDGET = 600          # starting gold
CORE_SHARE = 1 / 3        # a core grows while this share of the starts still contains it
MAX_CORES = 4
MAX_MIXED = 0.25          # share of a kind's starts that may fit an earlier kind too
ATTRIBUTES = 730          # the ability id of a point put into attributes
MIN_CORE = 0.10           # a core must describe at least this share of the starts, and 30 games
LAST_PARTS = 180          # boots are guessed from parts only if the game ended this soon after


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
    the game went on, and that alone makes upgrades look good. Aghanim's Shard and other things that are
    used up take no slot and are bought beside the build, so they are no step."""
    cls, items = item_class(), load()["items"]
    seen, out = set(), []
    for t, k in buys:
        if cls.get(k) == "major" and k not in seen and k not in EXTRAS:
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
    None when the parts are too few or fit several items, or the item has no parts."""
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


def intended_boots(row: Row, after: int, options: list[str]) -> str | None:
    """Gloves or a Belt also go into other items, so they only count if the game ended right after."""
    parts = {k for o in options for k in base_parts(o)} - {"boots"}
    last = max((t for t, k in row.buys if t > after and k in parts), default=None)
    return intended(row, after, options) if last is not None and row.g.dur - last <= LAST_PARTS else None


def start_items(r: Row) -> tuple[str, ...] | None:
    """What the player owned at the horn. None if the log misses it, or shows more than the gold
    allows because something was sold back."""
    items = load()["items"]
    got = Counter(k for t, k in r.buys if t < 0 and k != "tpscroll")
    for k, n in list(got.items()):
        got -= Counter({x: c * n for x, c in Counter(items[k]["parts"]).items()})
    cost = sum(items[k]["cost"] * n for k, n in got.items())
    return tuple(sorted(got.elements())) if 0 < cost <= SET_BUDGET else None


def common_core(sets: list[tuple[str, ...]]) -> Counter:
    """The items most starts share: add the most common next item while a third of the starts still fit.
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


def start_cores(sets: list[tuple[str, ...]], least: int) -> list[tuple[str, ...] | None]:
    """Which kind of start each game had: the common core of all starts, then the common core of the
    starts that are left, and so on. Chosen by how common they are, never by results.

    A start that fits two kinds belongs to neither. Counting it for the first one found would let the order
    of sorting decide which kind looks better. A core that mostly overlaps with earlier kinds is no kind of
    its own. A small core inside a bigger one is fine: it stands for the starts without the rest."""
    out, left = [None] * len(sets), list(range(len(sets)))
    for _ in range(MAX_CORES):
        core = common_core([sets[i] for i in left])
        fit = [i for i in left if core and Counter(sets[i]) >= core]
        if len(fit) < max(least, MIN_CORE * len(sets)):
            break
        mixed = sum(k is not None and not core <= Counter(k) and Counter(s) >= core for s, k in zip(sets, out))
        if mixed > MAX_MIXED * (mixed + len(fit)):
            break
        for i in fit:
            out[i] = tuple(sorted(core.elements()))
        left = [i for i in left if out[i] is None]
    kinds = {k: Counter(k) for k in out if k}
    for i, s in enumerate(sets):
        if out[i] and any(Counter(s) >= c and not c <= kinds[out[i]] for c in kinds.values()):
            out[i] = None
    return out


def ability_points(r: Row) -> list[int]:
    """Points in the order spent: the hero's own abilities, or attributes. The raw list also holds talents
    and, for Lone Druid, the bear's talents."""
    own = {*load()["heroes"][str(r.hero)]["abilities"], ATTRIBUTES}
    return [s for s in r.p["skills"] if s in own]


def maxed(r: Row, within: int = 30) -> list[tuple[int, int]]:
    """(ability, points spent by then) for each ability that reached level 4, in order."""
    got, out = Counter(), []
    for n, a in enumerate(ability_points(r)[:within], 1):
        got[a] += 1
        if got[a] == 4 and a != ATTRIBUTES:
            out.append((a, n))
    return out


def first_maxed(r: Row) -> tuple[int, int] | None:
    """The first ability to reach level 4, if by the tenth point."""
    return next(iter(maxed(r, 10)), None)


def first_boots(r: Row) -> tuple[int, str] | None:
    return next(((t, k) for t, k in r.buys if k in BOOTS), None)
