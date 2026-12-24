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
    """200 ranked matches over two days; every second one is parsed; some explorer days time out."""

    def __init__(self):
        self.headers, self.calls = {}, []
        heroes = [p["hero_id"] for p in RAW["players"]]
        focus = next(int(i) for i, h in load()["heroes"].items() if h["name"] == config.FOCUS[0])
        self.lineup = [focus] + heroes[1:]
        self.rows = {1000 + i: config.PATCH_START + i * 2 * DAY // 200 for i in range(200)}

    def get(self, url, headers=None, timeout=None):
        u = urlsplit(url); q = parse_qs(u.query); self.calls.append(u.path)
        if u.path.endswith("/explorer"):
            sql = q["sql"][0]
            assert "lobby_type = 7" in sql and "game_mode = 22" in sql and "avg_rank_tier >= 75" in sql
            a, b = map(int, re.search(r"start_time >= (\d+) AND start_time < (\d+)", sql).groups())
            if b - a >= DAY and a > config.PATCH_START:
                return Reply({"err": "canceling statement due to statement timeout", "rows": []}, 400)
            return Reply({"rows": [dict(match_id=str(m), start_time=t, avg_rank_tier=75, radiant_team=self.lineup[:5],
                                        dire_team=self.lineup[5:]) for m, t in self.rows.items() if a <= t < b]})
        if u.path.endswith("/parsedMatches"):
            top = int(q["less_than_match_id"][0])
            return Reply([{"match_id": str(m)} for m in sorted(range(980, top), reverse=True) if m % 2 == 0][:100])
        mid = int(u.path.rsplit("/", 1)[1])
        m = copy.deepcopy(RAW)
        m.update(match_id=mid, lobby_type=7, game_mode=22, start_time=self.rows[mid])
        for p, h in zip(m["players"], self.lineup):
            p.update(hero_id=h, lane_role=1)
        if mid % 10 == 0:
            m["players"][0]["leaver_status"] = 3
        return Reply(m)


@pytest.fixture
def crawl(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TARGET_GAMES", 60)
    server = FakeOpenDota()

    def make(per_day):
        store = Store(tmp_path / "state.sqlite")
        store.set("until", config.PATCH_START + 2 * DAY)
        client = Client(config.OPENDOTA, Cache(tmp_path / "cache"),
                        Limiter(tmp_path / "l.sqlite", "x", Limits(10_000, per_day)), session=server)
        return Crawler(client, store, log=lambda *_: None), store
    return make, server


def test_quota_stop_then_resume_repeats_nothing(crawl):
    make, server = crawl
    c, store = make(per_day=80)
    assert "daily quota" in c.run()
    first = store.counts()
    assert 0 < first["ok"] < 60
    before = list(server.calls)
    c, store = make(per_day=10_000)
    c.run()
    assert store.counts()["ok"] >= 60
    matches = [p for p in server.calls if "/matches/" in p]
    assert len(matches) == len(set(matches)), "a match was fetched twice"
    assert not [p for p in server.calls[len(before):] if p.endswith("/explorer")], "listed days were asked for again"


def test_only_parsed_matches_are_fetched_and_abandons_dropped(crawl):
    make, server = crawl
    c, store = make(per_day=10_000)
    c.run()
    ids = [int(p.rsplit("/", 1)[1]) for p in server.calls if "/matches/" in p]
    assert ids and all(i % 2 == 0 for i in ids)
    assert store.counts()["someone abandoned"] > 0
    assert all(r["rank"] == 75 for r in store.records())


def test_estimate_counts_what_is_left(crawl):
    make, _ = crawl
    c, _ = make(per_day=10_000)
    c.run(max_matches=20)
    e = c.estimate()
    assert e["ok"] < 30 and e["matches_needed"] > 0 and e["calls"] >= e["matches_needed"]
