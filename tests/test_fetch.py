import json
import multiprocessing as mp
import time

import pytest

from dotasolved.cache import Cache, canonical
from dotasolved.client import ApiError, Client
from dotasolved.limiter import DailyQuotaExhausted, Limiter, Limits, next_utc_midnight, MARGIN


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def limiter(tmp_path, per_minute=5, per_day=None, clock=None):
    c = clock or Clock()
    return Limiter(tmp_path / "l.sqlite", "x", Limits(per_minute, per_day), clock=c, sleep=c.sleep), c


def test_minute_window_is_never_exceeded(tmp_path):
    lim, c = limiter(tmp_path)
    stamps = []
    for _ in range(23):
        lim.acquire()
        stamps.append(c.t)
    for i, t in enumerate(stamps):
        assert sum(1 for u in stamps[: i + 1] if u > t - 60) <= 5


def test_cost_counts(tmp_path):
    lim, c = limiter(tmp_path, per_minute=20)
    t0 = c.t
    lim.acquire(10); lim.acquire(10)
    assert c.t == t0
    lim.acquire(10)
    assert c.t >= t0 + 60


def test_daily_quota_stops_and_resets(tmp_path):
    lim, c = limiter(tmp_path, per_minute=100, per_day=3)
    for _ in range(3):
        lim.acquire()
    with pytest.raises(DailyQuotaExhausted) as e:
        lim.acquire()
    assert e.value.resets_at == next_utc_midnight(c.t) + MARGIN
    c.t = e.value.resets_at + 1
    lim.acquire()


def test_server_count_wins_when_lower(tmp_path):
    lim, _ = limiter(tmp_path, per_minute=100, per_day=1000)
    ticket = lim.acquire()
    lim.report(1, ticket)
    lim.report(50, ticket)  # a stale, higher answer from a slower worker must not raise it
    lim.acquire()
    with pytest.raises(DailyQuotaExhausted):
        lim.acquire()


def _worker(path, n, q):
    lim = Limiter(path, "x", Limits(1000, 40))
    got = 0
    for _ in range(n):
        try:
            lim.acquire(); got += 1
        except DailyQuotaExhausted:
            break
    q.put(got)


def test_processes_share_one_budget(tmp_path):
    q = mp.Queue()
    ps = [mp.Process(target=_worker, args=(tmp_path / "l.sqlite", 25, q)) for _ in range(4)]
    [p.start() for p in ps]; [p.join() for p in ps]
    assert sum(q.get() for _ in ps) == 40


class Resp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._b, self.headers = status, body, headers or {}
        self.text = json.dumps(body)

    def json(self):
        return self._b


class Session:
    def __init__(self, *replies):
        self.replies, self.headers, self.calls = list(replies), {}, []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers))
        return self.replies.pop(0)


def client(tmp_path, *replies, key=None, clock=None):
    clock = clock or Clock()
    lim = Limiter(tmp_path / "l.sqlite", "x", Limits(1000, 1000), clock=clock, sleep=clock.sleep)
    s = Session(*replies)
    return Client("https://h/api", Cache(tmp_path / "c"), lim, api_key=key, session=s, sleep=lambda s: None), s


def test_second_call_is_served_from_cache(tmp_path):
    c, s = client(tmp_path, Resp(200, {"a": 1}))
    assert c.get("/m/1") == {"a": 1} == c.get("/m/1")
    assert len(s.calls) == 1


def test_404_is_remembered(tmp_path):
    c, s = client(tmp_path, Resp(404, {"error": "Not Found"}))
    assert c.get("/m/1") is None and c.get("/m/1") is None
    assert len(s.calls) == 1


def test_server_error_is_retried_and_not_cached(tmp_path):
    c, s = client(tmp_path, Resp(500), Resp(200, [1]))
    assert c.get("/m/1") == [1]
    c2, _ = client(tmp_path, *[Resp(500)] * 5)
    with pytest.raises(ApiError):
        c2.get("/m/2")
    assert not c2.cache.has(c2.url("/m/2"))


def test_daily_429_stops_every_worker(tmp_path):
    c, _ = client(tmp_path, Resp(429, {"error": "daily api limit exceeded"}))
    with pytest.raises(DailyQuotaExhausted):
        c.get("/m/1")
    c2, s2 = client(tmp_path, Resp(200, 1))
    with pytest.raises(DailyQuotaExhausted):
        c2.get("/m/2")
    assert not s2.calls


def test_yesterdays_refusal_does_not_lock_the_new_day(tmp_path):
    clock = Clock(); clock.t = next_utc_midnight(clock.t) + 1  # the server is still on the old day
    late = Resp(429, {"error": "daily api limit exceeded"}, {"X-Rate-Limit-Remaining-Day": "0"})
    c, s = client(tmp_path, late, Resp(200, 1, {"X-Rate-Limit-Remaining-Day": "2999"}), clock=clock)
    assert c.get("/m/1") == 1 and len(s.calls) == 2
    assert c.limiter.left_today() == 998  # both calls, and nothing else, are charged to the new day


def test_an_answer_to_yesterdays_call_is_not_todays_count(tmp_path):
    lim, c = limiter(tmp_path, per_minute=100, per_day=1000)
    c.t = next_utc_midnight(c.t) - 1
    ticket = lim.acquire()
    c.t += 2
    lim.report(5, ticket)
    assert lim.left_today() == 1000


def test_calls_the_server_never_saw_are_given_back(tmp_path):
    seen = {"X-Rate-Limit-Remaining-Day": "900"}
    c, _ = client(tmp_path, Resp(502), Resp(503), Resp(200, 1))
    c.get("/m/1")
    assert c.limiter.used_today() == 1
    c, _ = client(tmp_path, Resp(500, None, seen), Resp(200, 1, seen))
    c.get("/m/2")
    assert c.limiter.used_today() == 3  # this 500 came from the server itself, which counts it


def test_broken_json_is_retried(tmp_path):
    bad = Resp(200)
    bad.json = lambda: json.loads("{")
    c, _ = client(tmp_path, bad, Resp(200, {"a": 1}))
    assert c.get("/m/1") == {"a": 1}


def test_key_is_sent_in_header_and_never_stored(tmp_path):
    c, s = client(tmp_path, Resp(200, 1), key="SECRET")
    c.get("/m/1")
    assert s.calls[0][1]["Authorization"] == "Bearer SECRET" and "SECRET" not in s.calls[0][0]
    assert "SECRET" not in canonical("https://h/a?api_key=SECRET&b=1")
