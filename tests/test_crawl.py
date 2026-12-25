"""The whole pull against a fake OpenDota, including running out of quota and resuming."""
import copy
import fcntl
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from dotasolved import config, opendota
from dotasolved.cache import Cache
from dotasolved.client import ApiError, Client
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

    def make(per_day, session=server, clock=lambda: 1_800_000_000.0):
        store = Store(tmp_path / "state.sqlite")
        client = Client(config.OPENDOTA, Cache(tmp_path / "cache"),
                        Limiter(tmp_path / "l.sqlite", "x", Limits(10_000, per_day), clock=clock), session=session,
                        sleep=lambda s: None)
        return Crawler(client, store, log=lambda *_: None, now=lambda: config.PATCH_START + 3 * DAY), store
    return make, server


def test_quota_stop_then_resume_repeats_nothing(crawl):
    make, server = crawl
    c, store = make(per_day=60)
    assert "daily quota" in c.run() and c.resume_at
    first = store.counts()
    assert 0 < first["ok"] < 60
    c, store = make(per_day=10_000)
    c.run()
    assert store.counts()["ok"] >= 60 and not c.resume_at
    answered = [u for u in server.calls if "/matches/" in u or "explorer" in u]
    assert len(answered) == len(set(answered)), "something was asked for twice"


def test_unusable_matches_are_counted_and_replaced(crawl):
    make, _ = crawl
    c, store = make(per_day=10_000)
    c.run()
    n = store.counts()
    assert n["not parsed"] > 0 and n["someone abandoned"] > 0
    assert c.have()[c.names[config.FOCUS[0]]] >= 60
    assert all(r["rank"] == 75 for r in store.records())


def test_matches_come_from_every_listed_day(crawl):
    make, _ = crawl
    c, store = make(per_day=10_000)
    c.run(max_matches=40)
    days = Counter((r["start"] - config.PATCH_START) // DAY for r in store.records())
    assert set(days) == {0, 1} and min(days.values()) >= 8


def test_a_focus_run_stops_when_the_focus_heroes_are_done(crawl):
    make, _ = crawl
    c, store = make(per_day=10_000)
    hero, other = (c.names[n] for n in config.FOCUS[:2])
    c.stages = [{hero: 20}, {hero: 20, other: 500}]
    assert c.run(focus_only=True) == "the focus heroes have enough games"
    assert 20 <= c.have()[hero] < 40  # up to one batch too many, and nothing for the others
    c.stages[0] = {hero: 100_000}
    assert c.run(focus_only=True) == "every match with the focus heroes is in"


def test_a_day_listed_late_catches_up():
    listed = [(d * 1000 + i, [1], d) for d in range(4) for i in range(100)]
    p = opendota.Picker(listed, Counter(), Counter({0: 60, 1: 60, 2: 60}))
    days = Counter(p.next({1: 500}) // 1000 for _ in range(60))
    assert days[3] > 25 and max(days[d] for d in range(3)) - min(days[d] for d in range(3)) <= 1


def test_an_odd_match_does_not_stop_this_run_or_the_next(crawl, monkeypatch):
    make, _ = crawl
    c, store = make(per_day=10_000)
    real, bad = opendota.normalize, []

    def odd(body, rank):
        bad.append(body["match_id"])
        if body["match_id"] % 7 == 0:
            raise TypeError("null in a list")
        return real(body, rank)
    monkeypatch.setattr(opendota, "normalize", odd)
    c.run(max_matches=40)
    assert store.counts()["unreadable"] > 0 and store.counts()["ok"] > 0
    assert make(per_day=10_000)[0].run(max_matches=0) == "stopped at --max-matches"


def test_new_reading_rules_reread_the_cache_without_calls(crawl):
    make, server = crawl
    c, store = make(per_day=10_000)
    c.run(max_matches=20)
    calls, before = len(server.calls), store.counts()
    store.set("normalize", -1)
    make(per_day=10_000)[0].renormalize()
    assert store.counts() == before and len(server.calls) == calls


class Broken:
    """An API that answers every call with the same failure."""

    def __init__(self, status):
        self.status, self.headers, self.n = status, {}, 0

    def get(self, url, headers=None, timeout=None):
        self.n += 1
        if self.status is None:
            raise requests.ConnectionError("refused")
        return Reply({"error": "no"}, self.status)


@pytest.mark.parametrize("status", [None, 403, 503])
def test_an_outage_stops_the_run_and_keeps_the_quota(crawl, status):
    make, _ = crawl
    c, store = make(per_day=2950)
    c.list_next_day(); c.list_next_day()
    left = c.c.limiter.left_today()
    c, store = make(per_day=2950, session=Broken(status))
    assert "not answering" in c.run()
    assert c.c.limiter.left_today() == left and c.c.http.n < 200


def test_listing_failures_do_not_end_the_run(crawl):
    make, server = crawl
    c, _ = make(per_day=10_000)
    c.list_next_day()
    fine, c.c.get = c.c.get, lambda path, *a, **k: (_ for _ in ()).throw(ApiError(503, path)) if path == "/explorer" else fine(path, *a, **k)
    assert c.run(max_matches=20) == "stopped at --max-matches"


def test_max_matches_holds_across_quota_stops(crawl):
    make, _ = crawl
    c, store = make(per_day=45)
    c.run(max_matches=30)
    c.c.limiter.limits = Limits(10_000, 10_000)
    c.run(max_matches=30)
    assert sum(n for k, n in store.counts().items() if k != "listed") == 30


def test_a_second_run_is_refused(crawl):
    make, _ = crawl
    c, store = make(per_day=10_000)
    with open(store.folder / "run.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert "already" in c.run()


def test_estimate_agrees_with_the_real_crawl(crawl):
    make, _ = crawl
    c, store = make(per_day=10_000)
    assert c.estimate()["calls"] is None  # nothing listed, nothing known
    hero = c.names[config.FOCUS[0]]
    c.stages = [{hero: 60}, {hero: 60}]
    c.run(max_matches=30)
    tried = lambda: sum(n for k, n in store.counts().items() if k != "listed")
    before, guess = tried(), c.estimate()["matches_needed"]
    c.run()
    assert abs(guess - (tried() - before)) <= 16  # up to one batch


def test_a_focus_hero_is_done_only_at_its_own_target(crawl):
    make, _ = crawl
    c, store = make(per_day=10_000)
    a, b = (c.names[n] for n in config.FOCUS[:2])
    c.list_next_day()
    c.stages, c.have = [{a: 60}, {a: 30, b: 30}], lambda: Counter({a: 40, b: 40})
    assert c.estimate()["done"] == 1


def test_estimate_survives_a_day_without_usable_matches(crawl):
    make, _ = crawl
    c, store = make(per_day=10_000)
    c.list_next_day()
    for mid, _, _ in store.todo()[:30]:
        store.finish(mid, "not parsed")
    assert c.estimate()["matches_needed"] > 0
