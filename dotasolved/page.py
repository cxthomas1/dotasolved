"""Write site/index.html: one self-contained file with the results inside."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config
from .constants import load
from .results import collect

TEMPLATE = Path(__file__).with_name("page.html")


def names(data: dict) -> dict:
    """Only the names and costs the page shows."""
    c, items, abilities = load(), {}, {}

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("id", "pick", "common", "order", "first", "core"):
                    for one in v if isinstance(v, (list, tuple)) else [v]:
                        if isinstance(one, str) and one in c["items"]:
                            items[one] = {"name": c["items"][one]["name"], "cost": c["items"][one]["cost"]}
                        elif isinstance(one, str) and one.startswith("enhancement_"):
                            items[one] = {"name": one[12:].replace("_", " ").capitalize(), "cost": 0}
                        elif isinstance(one, int) and str(one) in c["abilities"]:
                            abilities[one] = c["abilities"][str(one)]
                else:
                    walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk(data["heroes"])
    heroes = {i: {"key": h["key"], "name": h["name"], "attr": h["attr"], "talents": h["talents"]} for i, h in c["heroes"].items()}
    return {"items": items, "abilities": abilities, "heroes": heroes}


def render(data: dict) -> str:
    blob = json.dumps(data | {"names": names(data), "built": int(time.time())}, separators=(",", ":"))
    return TEMPLATE.read_text().replace("/*DATA*/null", blob.replace("<", "\\u003c"))


def write_page(store, crawler, out: Path = config.SITE / "index.html") -> str:
    data = collect(store, crawler)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(data))
    return f"{out}: {data['matches']} matches, verdicts {data.get('tally', 'none yet')}"
