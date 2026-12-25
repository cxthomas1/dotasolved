"""Pictures of heroes, items and abilities, from Valve's own picture server.

`download` keeps the originals in data/icons. They are artwork, not match data, so this does not touch the
OpenDota budget. Pictures already on disk are kept, so a stopped run goes on where it was. `sheets` puts the
ones a page needs into one image per kind, small enough to go inside the page. The artwork belongs to Valve
and is not kept in git."""
from __future__ import annotations

import base64
import io
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config
from .constants import load

HOST = "https://cdn.cloudflare.steamstatic.com/apps/dota2/images/dota_react/"
FOLDER = config.DATA / "icons"
PNG = b"\x89PNG\r\n\x1a\n"
SIZES = {"heroes": (192, 108), "items": (88, 64), "abilities": (88, 64)}  # on the page, sharp on a phone


def wanted() -> list[str]:
    """heroes/ has the portraits, heroes/icons/ the small map icons. All recipes share one picture."""
    c = load()
    heroes = [h["key"] for h in c["heroes"].values()]
    return ([f"heroes/{k}.png" for k in heroes] + [f"heroes/icons/{k}.png" for k in heroes]
            + [f"items/{k}.png" for k in sorted({*c["items"], "recipe"})]
            + [f"abilities/{k}.png" for k in sorted({a["key"] for a in c["abilities"].values()})])


def fetch(name: str, folder: Path, get, tries=3) -> str:
    """'kept', 'new', 'missing' when Valve has no such picture, or 'failed'."""
    path = folder / name
    if path.exists():
        return "kept"
    for n in range(tries):
        if n:
            time.sleep(n)
        try:
            r = get(HOST + name, timeout=30)
        except OSError:  # requests' errors are OSErrors
            continue
        if r.status_code == 404:
            return "missing"
        if r.status_code == 200 and r.content.startswith(PNG):
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_bytes(r.content)
            part.replace(path)  # never leaves half a picture behind
            return "new"
    return "failed"


def download(folder: Path = FOLDER, get=None) -> dict[str, list[str]]:
    if get is None:
        import requests
        get = requests.Session().get
    names, out = wanted(), {"new": [], "kept": [], "missing": [], "failed": []}
    first = fetch(names[0], folder, get)  # a blocked or dead server shows at once, not after 1,500 tries
    if first == "failed":
        return out | {"failed": names}
    out[first].append(names[0])
    with ThreadPoolExecutor(8) as pool:
        for name, how in zip(names[1:], pool.map(lambda n: fetch(n, folder, get), names[1:])):
            out[how].append(name)
    return out


def sheet(kind: str, keys: list[str], folder: Path = FOLDER) -> dict | None:
    """One image with the pictures side by side, and where each one is. None if none are on disk."""
    keys = [k for k in sorted(set(keys)) if (folder / kind / f"{k}.png").exists()]
    if not keys:
        return None
    from PIL import Image, ImageOps
    (w, h), cols = SIZES[kind], math.ceil(math.sqrt(len(keys)))
    rows = math.ceil(len(keys) / cols)
    out = Image.new("RGB", (cols * w, rows * h), "#12302c")
    for n, k in enumerate(keys):
        with Image.open(folder / kind / f"{k}.png") as im:
            im = ImageOps.fit(im.convert("RGBA"), (w, h), Image.Resampling.LANCZOS)
            out.paste(im, (n % cols * w, n // cols * h), im)
    blob = io.BytesIO()
    out.save(blob, "WEBP", quality=82, method=6)
    return {"cols": cols, "rows": rows, "at": {k: n for n, k in enumerate(keys)},
            "src": "data:image/webp;base64," + base64.b64encode(blob.getvalue()).decode()}


def sheets(names: dict, folder: Path = FOLDER) -> dict:
    """The sheets for one page: all heroes, and the items and abilities it names."""
    keys = {"heroes": [h["key"] for h in names["heroes"].values()], "items": list(names["items"]),
            "abilities": [a["key"] for a in names["abilities"].values() if "key" in a]}
    return {kind: s for kind, ks in keys.items() if (s := sheet(kind, ks, folder))}
