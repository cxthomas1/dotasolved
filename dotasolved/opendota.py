"""Find and fetch matches on OpenDota, cheapest useful call first.

1. /explorer (SQL, costs 10 calls) lists ranked high-rank matches with both line-ups, a day at a time.
2. /parsedMatches (100 ids per call) says which matches have replay data. Explorer cannot see that table.
3. /matches/{id} (1 call) for matches in both lists, choosing those with the heroes we need most.
"""
from __future__ import annotations

import os
import time
from collections import Counter
import json

from . import config
from .cache import Cache
from .client import ApiError, Client
from .constants import load
from .limiter import DailyQuotaExhausted, Limiter, Limits
from .normalize import Skip, normalize
from .store import Store

DAY = 86400
QUEUE_LOW = 25  # look for more parsed ids when fewer useful matches than this are queued


def make_client() -> Client:
    key = os.environ.get("OPENDOTA_API_KEY") or None
    minute, day = config.KEYED if key else config.FREE
    limiter = Limiter(config.DATA / "limiter.sqlite", "opendota-key" if key else "opendota", Limits(minute, day))
    return Client(config.OPENDOTA, Cache(config.DATA / "cache"), limiter, api_key=key)


class Crawler:
    def __init__(self, client: Client, store: Store, log=print):
        self.c, self.s, self.log = client, store, log
        self.names = {h["name"]: int(i) for i, h in load()["heroes"].items()}
        self.focus = [self.names[n] for n in config.FOCUS]
        # The window is fixed on the first run, so every rerun asks for the same, already cached, pages.
        self.until = store.get("until")
        if not self.until:
            self.until = int(time.time()) // DAY * DAY
            store.set("until", self.until)

    # 1 ---------------------------------------------------------------------
    def list_matches(self) -> None:
        days = [(t, min(t + DAY, self.until)) for t in range(config.PATCH_START, self.until, DAY)]
        for a, b in reversed(days):
            if not self.s.get(f"listed:{a}"):
                n = self._list(a, b)
                self.s.set(f"listed:{a}", n + 1)
                self.log(f"listed {time.strftime('%d %b', time.gmtime(a))}: {n} ranked matches")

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

    # 2 ---------------------------------------------------------------------
    def find_parsed(self) -> bool:
        """One more page of parsed ids, newest first. False when the patch window is used up."""
        cur = self.s.get("parsed_cursor") or self.s.db.execute("SELECT MAX(id)+1 FROM matches").fetchone()[0]
        low = self.s.db.execute("SELECT MIN(id) FROM matches").fetchone()[0]
        if cur is None or cur <= low:
            return False
        ids = [int(r["match_id"]) for r in self.c.get("/parsedMatches", {"less_than_match_id": cur})]
        if not ids:
            return False
        found = self.s.mark_parsed(ids)
        self.s.set("parsed_cursor", min(ids))
        self.s.set("parsed_pages", [a + b for a, b in zip(self.s.get("parsed_pages", [0, 0]), (1, found))])
        return True

    # 3 ---------------------------------------------------------------------
    def have(self) -> Counter:
        """Usable games per hero so far."""
        n = Counter()
        for r in self.s.db.execute("SELECT heroes FROM matches WHERE status='ok'"):
            n.update(json.loads(r[0]))
        return n

    def run(self, max_matches: int | None = None) -> str:
        """Fetch until every hero has enough, the data runs out or the quota does. Returns the reason."""
        try:
            self.list_matches()
            have, done = self.have(), 0
            for wanted in (self.focus, sorted(self.names.values())):
                while True:
                    need = {h: config.TARGET_GAMES - have[h] for h in wanted if have[h] < config.TARGET_GAMES}
                    if not need:
                        break
                    if max_matches is not None and done >= max_matches:
                        return "stopped at --max-matches"
                    todo = [(sum(need.get(h, 0) for h in hs), i, hs) for i, hs in self.s.todo(parsed_only=True)]
                    todo = sorted((x for x in todo if x[0] > 0), reverse=True)
                    if len(todo) < QUEUE_LOW and self.find_parsed():
                        continue
                    if not todo:
                        break  # nothing left for these heroes
                    for _, mid, hs in todo[:QUEUE_LOW]:
                        if self.fetch(mid) == "ok":
                            have.update(hs)
                        done += 1
                        if done % 100 == 0:
                            self.log(f"{done} matches this run, {self.c.limiter.left_today()} calls left today, "
                                     + ", ".join(f"{n} {have[self.names[n]]}" for n in config.FOCUS))
            return "all matches with replay data are in" if need else "every hero has enough games"
        except DailyQuotaExhausted as e:
            return str(e)

    def fetch(self, mid: int) -> str:
        rank = self.s.db.execute("SELECT rank FROM matches WHERE id=?", (mid,)).fetchone()[0]
        try:
            rec = normalize(self.c.get(f"/matches/{mid}"), rank)
            self.s.finish(mid, "ok", rec)
            return "ok"
        except Skip as e:
            self.s.finish(mid, str(e))
            return str(e)

    # estimate ---------------------------------------------------------------
    def estimate(self) -> dict:
        """What full coverage would take, from the line-ups of the matches we know about."""
        have = self.have()
        ok = self.s.db.execute("SELECT COUNT(*) FROM matches WHERE status='ok'").fetchone()[0]
        tried = self.s.db.execute("SELECT COUNT(*) FROM matches WHERE status IS NOT NULL").fetchone()[0]
        listed = [hs for _, hs in self.s.todo(parsed_only=False)]
        seen = Counter(h for hs in listed for h in hs)
        total = max(len(listed), 1)
        need = {h: max(config.TARGET_GAMES - have[h], 0) for h in self.names.values()}
        # matches containing hero h are a fixed share of all matches; the rarest hero sets the total
        by_hero = {h: need[h] / (seen[h] / total) if seen[h] else None for h in need}
        known = [v for v in by_hero.values() if v]
        pages, found = self.s.get("parsed_pages", [0, 0])
        per_match = 1 / max(ok / tried, 0.05) + (pages / found if found else 0) if tried else None
        # picking matches by need lets rare heroes share games, so half the heroes set a realistic figure
        matches = int(np_percentile(known, 90)) if known else 0
        calls = int(matches * per_match) if per_match else None
        return {"done": sum(v == 0 for v in need.values()), "heroes": len(need), "ok": ok, "tried": tried,
                "matches_needed": matches, "slowest": int(max(known, default=0)), "calls": calls,
                "days_free": calls / config.FREE[1] if calls else None,
                "hours_key": calls / config.KEYED[0] / 60 if calls else None, "usd": calls / 10_000 if calls else None,
                "parsed_share": self._parsed_share()}

    def _parsed_share(self) -> float | None:
        cur = self.s.get("parsed_cursor")
        if not cur:
            return None
        a, b = self.s.db.execute("SELECT COUNT(*), SUM(parsed=1) FROM matches WHERE id>=?", (cur,)).fetchone()
        return b / a if a else None


def np_percentile(v, q):
    import numpy as np
    return np.percentile(v, q)
