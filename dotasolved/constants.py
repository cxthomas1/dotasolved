"""Game constants (names, costs, recipes, talents), trimmed from the npm package `dotaconstants`.

Constants are not match data. `python -m dotasolved constants` rebuilds constants.json.
"""
from __future__ import annotations

import io
import json
import re
import tarfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).with_name("constants.json")
REGISTRY = "https://registry.npmjs.org/dotaconstants/latest"

# Items worth a slot of their own although nothing is assembled into them.
STANDALONE = {"blink", "ghost", "aghanims_shard"}
EARLY = {"bottle", "infused_raindrop"}  # finished items without parts
MAJOR = {"moon_shard"}                 # tagged as a consumable
EXTRAS = {"aghanims_shard", "ultimate_scepter_2", "moon_shard"}  # used up at once: no slot, bought beside the build
BOOTS = {"power_treads", "phase_boots", "arcane_boots", "tranquil_boots", "travel_boots"}
MAJOR_COST = 1700  # finished items from this price are build slots; cheaper ones are "early items"


def _xp_table(patch: dict, stale: list[int]) -> list[int]:
    """Total XP per level. dotaconstants still has the pre-7.42 curve, so read the patch notes."""
    for line in patch.get("general", []):
        if "Level -- Old -- New" in line:
            steps = {int(m[1]): int(m[2]) for m in re.finditer(r"(?:^|>)(\d+) -- \d+ -- (\d+) -- ", line)}
            if sorted(steps) == list(range(2, 31)):
                total, out = 0, [0]
                for lvl in range(2, 31):
                    total += steps[lvl]
                    out.append(total)
                return out
    return stale


def build() -> dict:
    import requests
    meta = requests.get(REGISTRY, timeout=60).json()
    blob = requests.get(meta["dist"]["tarball"], timeout=120).content
    raw = {}
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        for name in ("heroes", "items", "abilities", "ability_ids", "hero_abilities", "patch", "patchnotes", "xp_level"):
            raw[name] = json.load(tar.extractfile(f"package/build/{name}.json"))
    return trim(raw, meta["version"])


def trim(raw: dict, version: str) -> dict:
    ids = {v: int(k) for k, v in raw["ability_ids"].items() if k.isdigit()}
    dname = lambda a: re.sub(r"\s+", " ", (raw["abilities"].get(a) or {}).get("dname") or a.replace("_", " ").title())
    heroes = {}
    for h in raw["heroes"].values():
        ha = raw["hero_abilities"][h["name"]]
        heroes[str(h["id"])] = {
            "key": h["name"].removeprefix("npc_dota_hero_"), "name": h["localized_name"],
            "attr": h["primary_attr"], "roles": h["roles"],
            "abilities": [ids[a] for a in ha["abilities"] if a != "generic_hidden" and a in ids],
            "talents": [{"id": ids[t["name"]], "tier": t["level"], "name": dname(t["name"])}
                        for t in ha["talents"] if t["name"] in ids],
        }
    wanted = {a for h in heroes.values() for a in h["abilities"]}
    names = {str(v): {"key": k, "name": dname(k)} for k, v in ids.items() if v in wanted}
    items = {k: {"id": v["id"], "name": v.get("dname") or k.replace("_", " ").title(), "cost": v.get("cost") or 0,
                 "parts": v.get("components") or [], "consumable": "consumable" in (v.get("qual") or "")}
             for k, v in raw["items"].items() if not k.startswith("recipe")}
    patch = raw["patch"][-1]
    notes = raw["patchnotes"].get(patch["name"].replace(".", "_"), {})
    letters = [k.replace("_", ".") for k in raw["patchnotes"] if k.startswith(patch["name"].replace(".", "_"))]
    return {"source": f"dotaconstants {version}",
            "patch": {"name": patch["name"], "latest": letters[-1] if letters else patch["name"],
                      "start": int(datetime.fromisoformat(patch["date"].replace("Z", "+00:00")).timestamp())},
            "xp": _xp_table(notes, raw["xp_level"]), "heroes": heroes, "abilities": names, "items": items}


def write() -> dict:
    c = build()
    PATH.write_text(json.dumps(c, separators=(",", ":"), sort_keys=True))
    load.cache_clear()
    return c


@lru_cache
def load() -> dict:
    return json.loads(PATH.read_text())


@lru_cache
def item_class() -> dict[str, str]:
    """'major' (a build slot), 'early' (cheap finished item or boots) or 'other' (part, consumable)."""
    out = {}
    for k, v in load()["items"].items():
        finished = (bool(v["parts"]) or k in STANDALONE) and not v["consumable"] and k != "ward_dispenser"
        if k in EARLY or k in BOOTS or (finished and 0 < v["cost"] < MAJOR_COST and k not in STANDALONE):
            out[k] = "early"
        elif k in MAJOR or (finished and v["cost"] > 0):
            out[k] = "major"
        else:
            out[k] = "other"
    return out
