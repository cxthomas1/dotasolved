"""Turn a raw OpenDota match into the compact record the statistics use, or say why it is dropped."""
from __future__ import annotations

from functools import lru_cache

from . import config
from .constants import load

SLOTS, BAG = [f"item_{i}" for i in range(6)], [f"backpack_{i}" for i in range(3)]
VERSION = 5  # raise this when records change; stored matches are then read again from the cache

MAX_JUMP = 15_000  # gold in one minute; real games stay under 12,000
BASE_CHARGES = {"tango": 3}  # one tango purchase gives three; every other item starts at one
RENAMED = {"guardian_shell": "defiant_shell"}  # OpenDota's name in the craft log: name everywhere else
# One ability that is logged under a second id while the hero is in another form.
SAME_ABILITY = {"kez_falcon_rush": "kez_echo_slash", "kez_talon_toss": "kez_grappling_claw",
                "kez_shodo_sai": "kez_kazurai_katana", "kez_ravens_veil": "kez_raptor_dance",
                "wisp_tether_break": "wisp_tether"}


class Skip(Exception):
    """The match cannot be used; the message is the reason, counted on the page."""


@lru_cache(1)
def same_ability() -> dict[int, int]:
    ids = {a["key"]: int(i) for i, a in load()["abilities"].items()}
    return {ids[a]: ids[b] for a, b in SAME_ABILITY.items() if a in ids and b in ids}


def clock_offset(match: dict) -> int:
    """Seconds to subtract so that 0 is the horn.

    Nearly every parse counts from the horn. One that counts from the start of the pre-game period
    runs on past the length of the match and has no purchase before 0. One item bought after the end is
    no sign of that.
    """
    if any(e["time"] < 0 for p in match["players"] for e in p.get("purchase_log") or []):
        return 0
    last = max([e["time"] for p in match["players"] for e in p.get("purchase_log") or []]
               + (match["players"][0].get("times") or [])[-1:], default=0)
    return (match.get("pre_game_duration") or 90) if last > match["duration"] + 30 else 0


def level_times(xp_t: list, times: list, offset: int, max_level: int, end: int) -> list[int | None]:
    """Second at which each level 1..30 was reached, interpolated between minute samples. A level reached
    after the last sample gets the end of the match."""
    table, out = load()["xp"], []
    for lvl, need in enumerate(table, 1):
        t = None
        if lvl <= max_level:
            prev_x, prev_t = 0, 0
            for x, tt in zip(xp_t, times):
                if x >= need:
                    t = tt if x == prev_x else prev_t + (need - prev_x) / (x - prev_x) * (tt - prev_t)
                    t = max(0, int(t - offset)) if need else 0
                    break
                prev_x, prev_t = x, tt
            t = end if t is None else t
        out.append(t)
    return out


def estimate_positions(team: list[dict]) -> dict[int, int]:
    """player_slot -> 1..5, for responses without OpenDota's own position_est.

    Same idea as odota/core (MIT): the three with most early farm are the cores, placed by lane;
    of the other two, the one in the safe lane is 5.
    """
    if len(team) != 5 or any(len(p.get("gold_t") or []) < 13 or not p.get("lh_t") for p in team):
        return {}
    early = lambda p, k: sum(p[k][10:13])
    rank = lambda k: {p["player_slot"]: i for i, p in enumerate(sorted(team, key=lambda p: -early(p, k)))}
    g, l = rank("gold_t"), rank("lh_t")
    order = sorted(team, key=lambda p: (g[p["player_slot"]] + l[p["player_slot"]], g[p["player_slot"]]))
    out = {}
    for group, wanted, prefer in ((order[:3], [1, 2, 3], {1: 1, 2: 2, 3: 3}), (order[3:], [4, 5], {1: 5, 2: 4, 3: 4})):
        left, rest = list(wanted), []
        for p in group:
            w = prefer.get(p.get("lane_role"))
            if w in left:
                left.remove(w); out[p["player_slot"]] = w
            else:
                rest.append(p)
        for p, w in zip(rest, left):
            out[p["player_slot"]] = w
    return out


def normalize(m: dict, listed_rank: float | None = None) -> dict:
    if not m or not m.get("players"):
        raise Skip("match not found")
    if m.get("lobby_type") != config.LOBBY_RANKED:
        raise Skip("not ranked")
    if m.get("game_mode") != config.MODE_ALL_DRAFT:
        raise Skip("not ranked All Pick")
    if m["start_time"] < config.PATCH_START:
        raise Skip("older patch")
    if m["duration"] < config.MIN_DURATION:
        raise Skip("under 10 minutes")
    players = m["players"]
    if len(players) != 10 or not all(p.get("hero_id") for p in players):
        raise Skip("not ten heroes")
    if any((p.get("leaver_status") or 0) >= 2 for p in players):
        raise Skip("someone abandoned")
    if not m.get("version") or not m.get("radiant_gold_adv") or not all(p.get("purchase_log") for p in players):
        raise Skip("not parsed")
    if any(not p.get("gold_t") or None in p["gold_t"] for p in players) or None in m["radiant_gold_adv"]:
        raise Skip("no gold data")
    if any(b - a > MAX_JUMP for p in players for a, b in zip(p["gold_t"], p["gold_t"][1:])):
        raise Skip("impossible gold")
    offset = clock_offset(m)
    same = same_ability()
    items = load()["items"]
    times = players[0].get("times") or [60 * i for i in range(len(m["radiant_gold_adv"]))]
    est = {}
    if any(p.get("position_est") is None for p in players):
        for side in (True, False):
            est |= estimate_positions([p for p in players if (p["player_slot"] < 128) == side])
    out = []
    for p in players:
        pos = est.get(p["player_slot"]) if est else p.get("position_est")
        if pos is None:
            raise Skip("no position")
        buys = []
        for e in p["purchase_log"]:
            if e["key"] in items and e["time"] - offset <= m["duration"]:  # a stack bought at once is one entry with its charges
                copies = max(int(e.get("charges") or 0) // BASE_CHARGES.get(e["key"], 1), 1)
                buys += [[e["time"] - offset, items[e["key"]]["id"]]] * copies
        out.append({
            "h": p["hero_id"], "pos": pos, "rad": int(p["player_slot"] < 128), "acc": p.get("account_id"),
            "lvl": p.get("level") or 0, "buys": buys,
            "gold": p["gold_t"], "xp": p.get("xp_t") or [],
            "skills": [same.get(s, s) for s in p.get("ability_upgrades_arr") or []],
            # what the hero carried when the game ended: in the six slots, and in the backpack
            "end": [k for s in SLOTS if (k := p.get(s))], "bag": [k for s in BAG if (k := p.get(s))],
            "neutral": [[e["time"] - offset, RENAMED.get(e.get("item_neutral"), e.get("item_neutral")), e.get("item_neutral_enhancement")]
                        for e in (p.get("neutral_item_history") or [])],
        })
        out[-1]["lvl_t"] = level_times(out[-1]["xp"], times, offset, out[-1]["lvl"], m["duration"])
    return {"id": m["match_id"], "start": m["start_time"], "dur": m["duration"], "win": int(bool(m["radiant_win"])),
            "rank": listed_rank, "t": [t - offset for t in times],
            "gadv": m["radiant_gold_adv"], "xadv": m.get("radiant_xp_adv") or [0] * len(m["radiant_gold_adv"]),
            "players": out}
