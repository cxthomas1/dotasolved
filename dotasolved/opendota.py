"""Find and fetch matches on OpenDota.

1. /explorer (SQL, costs 10 calls) lists a whole day of ranked high-rank matches with both line-ups.
2. /matches/{id} (1 call) fetches one. We take the hero furthest from its target, then a random listed
   match with that hero, so a hero's sample is spread over the patch and not picked by who else played.

Nearly every match at this rank has replay data. The few that do not cost one call and are skipped.
"""
from __future__ import annotations

import json
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from . import config
from .cache import Cache
from .client import ApiError, Client
from .constants import load
from .limiter import DailyQuotaExhausted, Limiter, Limits
from .normalize import Skip, normalize
from .store import Store

DAY = 86400


def make_client() -> Client:
    key = os.environ.get("OPENDOTA_API_KEY") or None
    minute, day = config.KEYED if key else config.FREE
    limiter = Limiter(config.DATA / "limiter.sqlite", "opendota-key" if key else "opendota", Limits(minute, day))
    return Client(config.OPENDOTA, Cache(config.DATA / "cache"), limiter, api_key=key)


class Picker:
    """Which match next. Also used without network to work out how long full coverage takes."""

    def __init__(self, listed: list[tuple[int, list[int]]], have: Counter, seed: int = 7):
        self.have, self.used, self.rng = Counter(have), set(), random.Random(seed)
        self.pool, self.heroes = defaultdict(list), {}
        self.add(listed)

    def add(self, listed: list[tuple[int, list[int]]]) -> None:
        for mid, hs in listed:
            if mid not in self.heroes:
                self.heroes[mid] = hs
                for h in hs:
                    self.pool[h].append(mid)
        for h in self.pool:
            self.rng.shuffle(self.pool[h])

    def next(self, targets: dict[int, int]) -> int | None:
        """A match for the hero furthest from its target. None when no listed match helps any more."""
        for h in sorted((h for h in targets if self.have[h] < targets[h]), key=lambda h: (self.have[h] / targets[h], h)):
            while self.pool[h]:
                mid = self.pool[h].pop()
                if mid not in self.used:
                    self.used.add(mid)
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
        self.stages = [{self.names[n]: config.FOCUS_GAMES for n in config.FOCUS},
                       {h: config.TARGET_GAMES for h in self.names.values()}]
        self.until = int(now() - DAY) // DAY * DAY  # leave the last day for replays to be read

    # listing ---------------------------------------------------------------
    def days(self) -> tuple[list[int], list[int]]:
        every = list(range(config.PATCH_START, self.until, DAY))
        done = [a for a in every if self.s.get(f"listed:{a}")]
        return done, [a for a in every if a not in done]

    def list_next_day(self) -> bool:
        """List the day furthest from those already listed, so the sample covers the whole patch."""
        done, left = self.days()
        if not left:
            return False
        a = max(left, key=lambda d: (min((abs(d - x) for x in done), default=0), d))
        n = self._list(a, a + DAY)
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

    def run(self, max_matches: int | None = None) -> str:
        """Fetch until every hero has enough, the data runs out or the quota does. Returns the reason."""
        try:
            self._finish_cached()
            picker, done = Picker(self.s.todo(), self.have()), 0
            size = config.WORKERS_KEYED if self.c.api_key else config.WORKERS
            with ThreadPoolExecutor(size) as threads:
                for targets in self.stages:
                    while picker.short(targets):
                        batch = []
                        while len(batch) < size * 4 and (max_matches is None or done + len(batch) < max_matches):
                            mid = picker.next(targets)
                            if mid is None:
                                break
                            batch.append(mid)
                        if not batch:
                            if max_matches is not None and done >= max_matches:
                                return "stopped at --max-matches"
                            if not self.list_next_day():
                                break  # every match of the patch with these heroes is in
                            picker.add(self.s.todo())
                            continue
                        self._fetch(batch, picker, threads)
                        if (done + len(batch)) // 100 > done // 100:
                            self.log(f"{done + len(batch)} matches this run, calls left today: {self.c.limiter.left_today()}, "
                                     + ", ".join(f"{n} {picker.have[self.names[n]]}" for n in config.FOCUS))
                        done += len(batch)
            return "every match of the patch is in" if picker.short(self.stages[1]) else "every hero has enough games"
        except DailyQuotaExhausted as e:
            return str(e)

    def _fetch(self, batch: list[int], picker: Picker, threads: ThreadPoolExecutor) -> None:
        """Download together, store one by one. What arrived before a quota stop is kept."""
        stop = None
        for mid, job in [(m, threads.submit(self.c.get, f"/matches/{m}")) for m in batch]:
            try:
                body = job.result()
            except DailyQuotaExhausted as e:
                stop = e
                continue
            except ApiError as e:
                self.log(f"match {mid}: {e}. Left for the next run")
                picker.failed(mid)
                continue
            if self.store(mid, body) != "ok":
                picker.failed(mid)
        if stop:
            raise stop

    def _finish_cached(self) -> None:
        """Use responses that are on disk but were not processed, for example after a crash."""
        for mid, _ in self.s.todo():
            url = f"{self.c.base}/matches/{mid}"
            if self.c.cache.has(url) and (hit := self.c.cache.get(url)):
                self.store(mid, hit["body"])

    def store(self, mid: int, body: dict | None) -> str:
        rank = self.s.db.execute("SELECT rank FROM matches WHERE id=?", (mid,)).fetchone()[0]
        try:
            self.s.finish(mid, "ok", normalize(body, rank))
            return "ok"
        except Skip as e:
            self.s.finish(mid, str(e))
            return str(e)

    # estimate ---------------------------------------------------------------
    def estimate(self) -> dict:
        """What full coverage would take: plays the crawl forward on the line-ups already listed."""
        counts, have = self.s.counts(), self.have()
        ok = counts.get("ok", 0)
        tried = sum(n for k, n in counts.items() if k != "listed")
        yield_ = ok / tried if tried >= 20 else 0.95
        todo, (done_days, left) = self.s.todo(), self.days()
        picker, picks = Picker(todo, have), 0
        for targets in self.stages:
            while (mid := picker.next(targets)) is not None:
                picks += 1
                if picker.rng.random() > yield_:
                    picker.failed(mid)
        # Heroes the listed days cannot fill need more days, or more time to pass on this patch.
        short = {h: t - picker.have[h] for h, t in self.stages[1].items() if picker.have[h] < t}
        if short and done_days:
            picks += int(sum(short.values()) / yield_)
        calls = picks + (10 * len(left) if short else 0)
        return {"done": sum(have[h] >= t for h, t in self.stages[1].items()), "heroes": len(self.names),
                "ok": ok, "tried": tried, "matches_needed": picks, "calls": calls, "days_free": calls / config.FREE[1],
                "hours_key": calls / config.KEYED[0] / 60, "usd": calls / 10_000,
                "days_listed": len(done_days), "days_total": len(done_days) + len(left)}
