"""Find and fetch matches on OpenDota.

1. /explorer (SQL, costs 10 calls) lists a whole day of ranked high-rank matches with both line-ups.
2. /matches/{id} (1 call) fetches one. We take the hero furthest from its target, then a random listed
   day, then a random match with that hero on that day, so no part of the patch dominates.

The focus heroes come first. Until they are done, every other hero's games include one of them.
Nearly every match at this rank has replay data. The few that do not cost one call and are skipped.
"""
from __future__ import annotations

import json
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

from . import config
from .cache import Cache
from .client import ApiError, Client
from .constants import load
from .limiter import DailyQuotaExhausted, Limiter, Limits
from .normalize import VERSION, Skip, normalize
from .store import Store

DAY = 86400
GIVE_UP = 8  # failed matches in a row that mean the API, not the match, is the problem


class ApiDown(RuntimeError):
    pass


def make_client() -> Client:
    key = os.environ.get("OPENDOTA_API_KEY") or None
    minute, day = config.KEYED if key else config.FREE
    limiter = Limiter(config.DATA / "limiter.sqlite", "opendota-key" if key else "opendota", Limits(minute, day))
    return Client(config.OPENDOTA, Cache(config.DATA / "cache"), limiter, api_key=key)


class Picker:
    """Which match next. Also used without network to work out how long full coverage takes."""

    def __init__(self, listed: list[tuple[int, list[int], int]], have: Counter, taken: Counter = Counter(), seed: int = 7):
        """taken: matches fetched so far per day"""
        self.have, self.taken, self.size, self.rng = Counter(have), Counter(taken), Counter(taken), random.Random(seed)
        self.pool, self.heroes, self.used = defaultdict(lambda: defaultdict(list)), {}, set()
        self.add(listed)

    def add(self, listed: list[tuple[int, list[int], int]]) -> None:
        """listed: (match id, hero ids, day)"""
        for mid, hs, day in listed:
            if mid not in self.heroes:
                self.heroes[mid] = hs; self.size[day] += 1
                for h in hs:
                    self.pool[h][day].append(mid)
        for days in self.pool.values():
            for ids in days.values():
                self.rng.shuffle(ids)

    def next(self, targets: dict[int, int]) -> int | None:
        """A match for the hero furthest from its target, from the day with the smallest share fetched so far.
        None when no listed match helps any more."""
        for h in sorted((h for h in targets if self.have[h] < targets[h]), key=lambda h: (self.have[h] / targets[h], h)):
            days = self.pool[h]
            while days:
                day = min(sorted(days), key=lambda d: self.taken[d] / self.size[d])
                mid = days[day].pop()
                if not days[day]:
                    del days[day]
                if mid not in self.used:
                    self.used.add(mid); self.taken[day] += 1
                    self.have.update(self.heroes[mid])  # taken back by `failed` if the match is no use
                    return mid
        return None

    def short(self, targets: dict[int, int]) -> bool:
        return any(self.have[h] < t for h, t in targets.items())

    def failed(self, mid: int) -> None:
        self.have.subtract(self.heroes[mid])


class Crawler:
    def __init__(self, client: Client, store: Store, log=print, now=time.time):
        self.c, self.s, self.log = client, store, log
        self.names = {h["name"]: int(i) for i, h in load()["heroes"].items()}
        # Focus heroes first, with more games; then every hero.
        self.focus = [self.names[n] for n in config.FOCUS]
        self.stages = [{h: config.FOCUS_GAMES for h in self.focus},
                       {h: config.TARGET_GAMES for h in self.names.values()}]
        self.until = int(now() - DAY) // DAY * DAY  # leave the last day for replays to be read
        self.done = self.failed_lists = 0
        self.resume_at = None  # when the quota is back, after a quota stop

    # listing ---------------------------------------------------------------
    def days(self) -> tuple[list[int], list[int]]:
        every = list(range(config.PATCH_START, self.until, DAY))
        done = [a for a in every if self.s.get(f"listed:{a}")]
        return done, [a for a in every if a not in done]

    def list_next_day(self) -> bool:
        """List the day furthest from those already listed, so any stop leaves the patch evenly covered."""
        done, left = self.days()
        if not left or self.failed_lists >= 2:
            return False
        a = max(left, key=lambda d: (min((abs(d - x) for x in done), default=0), d))
        try:
            n = self._list(a, a + DAY)
        except ApiError as e:
            self.failed_lists += 1
            self.log(f"could not list {time.strftime('%d %b', time.gmtime(a))}: {e}")
            return False
        self.s.set(f"listed:{a}", n + 1)
        self.log(f"listed {time.strftime('%d %b', time.gmtime(a))}: {n} ranked matches")
        return True

    def _list(self, a: int, b: int) -> int:
        sql = ("SELECT match_id, start_time, avg_rank_tier, radiant_team, dire_team FROM public_matches "
               f"WHERE start_time >= {a} AND start_time < {b} AND lobby_type = {config.LOBBY_RANKED} "
               f"AND game_mode = {config.MODE_ALL_DRAFT} AND avg_rank_tier >= {config.MIN_RANK} "
               f"AND num_rank_tier >= {config.MIN_RANKED_PLAYERS} AND duration >= {config.MIN_DURATION}")
        try:
            body = self.c.get("/explorer", {"sql": sql}, cost=10)
        except ApiError as e:
            if e.status == 400 and b - a > 1800:  # 15 s query limit: ask for half the time
                mid = (a + b) // 2
                return self._list(a, mid) + self._list(mid, b)
            raise
        rows = body["rows"]
        self.s.add_listed([(int(r["match_id"]), r["start_time"], r["avg_rank_tier"], r["radiant_team"] + r["dire_team"])
                           for r in rows])
        return len(rows)

    # fetching ----------------------------------------------------------------
    def have(self) -> Counter:
        """Usable games per hero so far."""
        n = Counter()
        for r in self.s.db.execute("SELECT heroes FROM matches WHERE status='ok'"):
            n.update(json.loads(r[0]))
        return n

    def run(self, max_matches: int | None = None, focus_only: bool = False) -> str:
        """Fetch until every hero has enough, the data runs out or the quota does. Returns the reason.
        `focus_only` stops when the focus heroes have enough.

        `max_matches` counts from when this Crawler was made, so it holds across quota stops.
        """
        with open(self.s.folder / "run.lock", "w") as lock:
            try:
                if fcntl:  # either lock is freed by the system if we crash
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return "another run is already going"
            self.resume_at = None
            self.renormalize()
            try:
                return self._run(max_matches, focus_only)
            except DailyQuotaExhausted as e:
                self.resume_at = e.resets_at
                return str(e)
            except ApiDown as e:
                return str(e)

    def _run(self, max_matches: int | None, focus_only: bool) -> str:
        picker = Picker(self.s.todo(), self.have(), self.s.fetched_days())
        size = config.WORKERS_KEYED if self.c.api_key else config.WORKERS
        self.misses = 0
        with ThreadPoolExecutor(size) as threads:
            for targets in self.stages[:1] if focus_only else self.stages:
                while picker.short(targets):
                    if max_matches is not None and self.done >= max_matches:
                        return "stopped at --max-matches"
                    # Twelve days before the first match, then one more day per hundred matches.
                    if len(self.days()[0]) < 12 + sum(picker.have.values()) // 1000 and self.list_next_day():
                        picker.add(self.s.todo())
                        continue
                    room = size * 4 if max_matches is None else min(size * 4, max_matches - self.done)
                    batch = [m for m in (picker.next(targets) for _ in range(room)) if m is not None]
                    if not batch:
                        if not self.list_next_day():
                            break  # every match of the patch with these heroes is in
                        picker.add(self.s.todo())
                        continue
                    before = self.done
                    self._fetch(batch, picker, threads)
                    if self.done // 100 > before // 100:
                        self.log(f"{self.done} matches this run, calls left today: {self.c.limiter.left_today()}, "
                                 + ", ".join(f"{n} {picker.have[self.names[n]]}" for n in config.FOCUS))
        if focus_only:
            return "every match with the focus heroes is in" if picker.short(self.stages[0]) else "the focus heroes have enough games"
        return "every match of the patch is in" if picker.short(self.stages[1]) else "every hero has enough games"

    def _fetch(self, batch: list[int], picker: Picker, threads: ThreadPoolExecutor) -> None:
        """Download together, store one by one. What arrived before a stop is kept."""
        stop = None
        for mid, job in [(m, threads.submit(self.c.get, f"/matches/{m}")) for m in batch]:
            try:
                body = job.result()
            except DailyQuotaExhausted as e:
                stop = stop or e
                continue
            except ApiError as e:
                picker.failed(mid)
                self.misses += 1
                self.log(f"match {mid}: {e}. Left for the next run")
                if e.status in (400, 401, 403) or self.misses >= GIVE_UP:
                    stop = stop or ApiDown(f"OpenDota is not answering ({e}). Nothing is lost; run again later.")
                continue
            self.misses = 0
            self.done += 1
            if self.store(mid, body) != "ok":
                picker.failed(mid)
        if stop:
            raise stop

    def renormalize(self) -> None:
        """Process responses that are on disk but not in the store: after a crash, or because the way
        matches are read has changed since they were stored. Costs no calls."""
        if self.s.get("normalize") != VERSION:
            self.s.forget_records()
            self.s.set("normalize", VERSION)
        for mid, _, _ in self.s.todo():
            url = f"{self.c.base}/matches/{mid}"
            if self.c.cache.has(url) and (hit := self.c.cache.get(url)):
                self.store(mid, hit["body"])

    def store(self, mid: int, body: dict | None) -> str:
        rank = self.s.db.execute("SELECT rank FROM matches WHERE id=?", (mid,)).fetchone()[0]
        rec = None
        try:
            rec, status = normalize(body, rank), "ok"
        except Skip as e:
            status = str(e)
        except Exception as e:  # one odd match must not stop every later run; the raw body stays in the cache
            status = "unreadable"
            self.log(f"match {mid} could not be read: {type(e).__name__} {e}")
        self.s.finish(mid, status, rec)
        return status

    # estimate ---------------------------------------------------------------
    def estimate(self) -> dict:
        """What full coverage would take: plays the crawl forward on the line-ups already listed."""
        counts, have = self.s.counts(), self.have()
        ok = counts.get("ok", 0)
        tried = sum(n for k, n in counts.items() if k != "listed")
        done_days, left = self.days()
        out = {"done": sum(have[h] >= max(t, self.stages[0].get(h, 0)) for h, t in self.stages[1].items()), "heroes": len(self.names), "ok": ok,
               "tried": tried, "days_listed": len(done_days), "days_total": len(done_days) + len(left),
               "focus_done": all(have[h] >= t for h, t in self.stages[0].items()), "calls": None}
        if not done_days:
            return out  # nothing is known yet about how often each hero is played
        yield_ = max(ok / tried, 0.05) if tried >= 20 else 0.95
        picker, picks = Picker(self.s.todo(), have, self.s.fetched_days()), 0
        for targets in self.stages:
            while (mid := picker.next(targets)) is not None:
                picks += 1
                if picker.rng.random() > yield_:
                    picker.failed(mid)
        # Heroes the listed days cannot fill need more days, or more time to pass on this patch.
        picks += int(sum(max(t - picker.have[h], 0) for h, t in self.stages[1].items()) / yield_)
        calls = picks + 10 * len(left)
        return out | {"matches_needed": picks, "calls": calls, "days_free": calls / config.FREE[1],
                      "hours_key": calls / config.KEYED[0] / 60, "usd": (picks + len(left)) / 10_000}
