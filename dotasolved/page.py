"""Write site/index.html: one self-contained file with the results inside."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config
from .constants import load
from .games import ATTRIBUTES
from .icons import FOLDER, sheets
from .results import collect

ABILITY_KEYS = ("id", "pick", "common", "order", "first", "rival", "strongest", "or", "lead", "moved")
TEMPLATE = Path(__file__).with_name("page.html")


def names(data: dict) -> dict:
    """Only the names and costs the page shows."""
    c, items, abilities = load(), {}, {}

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ABILITY_KEYS:
                    for one in v if isinstance(v, (list, tuple)) else [v]:
                        if isinstance(one, int) and str(one) in c["abilities"]:
                            abilities[one] = c["abilities"][str(one)]
                        elif one == ATTRIBUTES:
                            abilities[one] = {"name": "Attributes"}
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            for one in x.split(","):  # a start is several items in one name
                if one in c["items"]:
                    items[one] = {"name": c["items"][one]["name"], "cost": c["items"][one]["cost"]}
                elif one.startswith("enhancement_"):
                    items[one] = {"name": one[12:].replace("_", " ").capitalize(), "cost": 0}
    walk(data["heroes"])
    for k in items:  # so that an upgrade can say what it is built from
        if parts := [p for p in c["items"][k]["parts"] if p in items] if k in c["items"] else None:
            items[k]["parts"] = parts
    heroes = {i: {"key": h["key"], "name": h["name"], "attr": h["attr"], "talents": h["talents"]} for i, h in c["heroes"].items()}
    return {"items": items, "abilities": abilities, "heroes": heroes}


def render(data: dict, icons: Path = FOLDER) -> str:
    known = names(data)
    blob = json.dumps(data | {"names": known, "sheets": sheets(known, icons), "built": int(time.time())}, separators=(",", ":"))
    return TEMPLATE.read_text().replace("/*DATA*/null", blob.replace("<", "\\u003c"))


def write_page(store, crawler, out: Path = config.SITE / "index.html") -> str:
    data = collect(store, crawler)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(data))
    return f"{out}: {data['matches']} matches, verdicts {data.get('tally', 'none yet')}"
