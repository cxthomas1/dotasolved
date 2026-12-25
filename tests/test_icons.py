import base64
import io

import requests
from PIL import Image

from dotasolved import icons
from dotasolved.constants import load
from dotasolved.page import render

PIC = icons.PNG + b"rest"


class Server:
    """Answers from a table; everything else is a picture."""
    def __init__(self, special=None):
        self.special, self.asked = special or {}, []

    def __call__(self, url, timeout):
        name = url.removeprefix(icons.HOST)
        self.asked.append(name)
        got = self.special.get(name, (200, PIC))
        if isinstance(got, Exception):
            raise got
        return type("R", (), {"status_code": got[0], "content": got[1]})


def test_every_hero_and_item_is_asked_for_once():
    names, c = icons.wanted(), load()
    assert len(names) == len(set(names)) == 2 * len(c["heroes"]) + len(c["items"]) + 1 + len({a["key"] for a in c["abilities"].values()})
    assert {"heroes/antimage.png", "heroes/icons/antimage.png", "items/blink.png", "items/recipe.png"} <= set(names)


def test_pictures_are_saved_once_and_problems_are_named(tmp_path, monkeypatch):
    monkeypatch.setattr(icons.time, "sleep", lambda s: None)
    server = Server({"items/blink.png": (404, b""), "items/tango.png": (200, b"<html>"), "items/manta.png": requests.ConnectionError("x")})
    got = icons.download(tmp_path, server)
    assert got["missing"] == ["items/blink.png"] and sorted(got["failed"]) == ["items/manta.png", "items/tango.png"]
    assert (tmp_path / "heroes/icons/sven.png").read_bytes() == PIC
    assert not (tmp_path / "items/tango.png").exists() and not list(tmp_path.rglob("*.part"))
    again = Server()
    got = icons.download(tmp_path, again)
    assert sorted(got["new"]) == sorted(again.asked) == ["items/blink.png", "items/manta.png", "items/tango.png"]


def test_a_blocked_server_is_noticed_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(icons.time, "sleep", lambda s: None)
    asked = []

    def blocked(url, timeout):
        asked.append(url)
        raise requests.exceptions.ProxyError("no")
    got = icons.download(tmp_path, blocked)
    assert len(got["failed"]) == len(icons.wanted()) and len(asked) == 3


def test_a_sheet_holds_each_picture_at_its_place(tmp_path):
    colours = {"blink": (250, 0, 0), "manta": (0, 250, 0), "tango": (0, 0, 250)}
    (tmp_path / "items").mkdir()
    for k, c in colours.items():
        Image.new("RGB", (88, 64), c).save(tmp_path / f"items/{k}.png")
    s = icons.sheet("items", [*colours, "gone"], tmp_path)
    assert (s["cols"], s["rows"]) == (2, 2) and set(s["at"]) == set(colours)
    im = Image.open(io.BytesIO(base64.b64decode(s["src"].split(",")[1]))).convert("RGB")
    for k, n in s["at"].items():
        got = im.getpixel((n % 2 * 88 + 44, n // 2 * 64 + 32))
        assert all(abs(a - b) < 20 for a, b in zip(got, colours[k]))


def test_a_page_without_pictures_still_builds(tmp_path):
    assert '"sheets":{}' in render({"heroes": {}}, tmp_path)
