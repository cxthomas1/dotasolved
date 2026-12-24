"""The whole pull against a fake OpenDota, including running out of quota and resuming."""
import copy
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from dotasolved import config
from dotasolved.cache import Cache
from dotasolved.client import Client
from dotasolved.constants import load
from dotasolved.limiter import Limiter, Limits
from dotasolved.opendota import DAY, Crawler
from dotasolved.store import Store

RAW = json.loads((Path(__file__).parent / "fixtures/match_7490235544.json").read_text())


class Reply:
    def __init__(self, body, status=200):
        self.status_code, self.body, self.headers, self.text = status, body, {}, json.dumps(body)

    def json(self):
        return copy.deepcopy(self.body)


class FakeOpenDota:
    """200 ranked matches over two days; every fifth has no replay data; some explorer days time out."""

    def __init__(self):
        self.headers, self.calls = {}, []
        heroes = [p["hero_id"] for p in RAW["players"]]
        focus = next(int(i) for i, h in load()["heroes"].items() if h["name"] == config.FOCUS[0])
        self.lineup = [focus] + heroes[1:]
        self.rows = {1000 + i: config.PATCH_START + i * 2 * DAY // 200 for i in range(200)}

    def get(self, url, headers=None, timeout=None):
        u = urlsplit(url); q = parse_qs(u.query); self.calls.append(url)
        if u.path.endswith("/explorer"):
            sql = q["sql"][0]
            assert "lobby_type = 7" in sql and "game_mode = 22" in sql and "avg_rank_tier >= 75" in sql
            a, b = map(int, re.search(r"start_time >= (\d+) AND start_time < (\d+)", sql).groups())
            if b - a >= DAY and a > config.PATCH_START:
                return Reply({"err": "canceling statement due to statement timeout", "rows": []}, 400)
            return Reply({"rows": [dict(match_id=str(m), start_time=t, avg_rank_tier=75, radiant_team=self.lineup[:5],
                                        dire_team=self.lineup[5:]) for m, t in self.rows.items() if a <= t < b]})
        mid = int(u.path.rsplit("/", 1)[1])
        m = copy.deepcopy(RAW)
        m.update(match_id=mid, lobby_type=7, game_mode=22, start_time=self.rows[mid])
        for p, h in zip(m["players"], self.lineup):
            p.update(hero_id=h, lane_role=1)
        if mid % 10 == 0:
            m["players"][0]["leaver_status"] = 3
        elif mid % 5 == 0:
            m["version"] = None
        return Reply(m)


@pytest.fixture
def crawl(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TARGET_GAMES", 60)
    monkeypatch.setattr(config, "FOCUS_GAMES", 60)
    server = FakeOpenDota()

    def make(per_day):
        store = Store(tmp_path / "state.sqlite")
        client = Client(config.OPENDOTA, Cache(tmp_path / "cache"),
                        Limiter(tmp_path / "l.sqlite", "x", Limits(10_000, per_day)), session=server)
        return Crawler(client, store, log=lambda *_: None, now=lambda: config.PATCH_START + 3 * DAY), store
    return make, server


def test_quota_stop_then_resume_repeats_nothing(crawl):
    make, server = crawl
    c, store = make(per_day=60)
    assert "daily quota" in c.run()
    first = store.counts()
    assert 0 < first["ok"] < 60
    c, store = make(per_day=10_000)
    c.run()
    assert store.counts()["ok"] >= 60
    answered = [u for u in server.calls if "/matches/" in u or "explorer" in u]
    assert len(answered) == len(set(answered)), "something was asked for twice"


def test_unusable_matches_are_counted_and_replaced(crawl):
    make, _ = crawl
    c, store = make(per_day=10_000)
    c.run()
    n = store.counts()
    assert n["not parsed"] > 0 and n["someone abandoned"] > 0
    focus = c.names[config.FOCUS[0]]
    assert c.have()[focus] >= 60
    assert all(r["rank"] == 75 for r in store.records())


def test_downloaded_but_unprocessed_matches_are_used(crawl):
    make, server = crawl
    c, store = make(per_day=10_000)
    c.list_next_day()
    mid = store.todo()[1][0]
    c.c.get(f"/matches/{mid}")
    c.run(max_matches=0)
    assert store.db.execute("SELECT status FROM matches WHERE id=?", (mid,)).fetchone()[0]


def test_estimate_agrees_with_the_real_crawl(crawl):
    make, _ = crawl
    c, store = make(per_day=10_000)
    hero = c.names[config.FOCUS[0]]
    c.stages = [{hero: 60}, {hero: 60}]
    c.run(max_matches=30)
    tried = lambda: sum(n for k, n in store.counts().items() if k != "listed")
    before, guess = tried(), c.estimate()["matches_needed"]
    c.run()
    assert abs(guess - (tried() - before)) <= 16  # up to one batch
