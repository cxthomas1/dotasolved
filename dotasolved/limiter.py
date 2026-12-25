"""One rate limiter for every process and thread, kept in SQLite.

All network access goes through `Limiter.acquire`. State lives on disk, so parallel
workers, subagents and restarted runs all draw on the same budget. The server's own
"remaining" headers win over our count, because the free tier is metered per IP and
other programs may share it.
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


class DailyQuotaExhausted(RuntimeError):
    """No calls left until `resets_at` (unix seconds)."""

    def __init__(self, api: str, resets_at: float):
        self.api, self.resets_at = api, resets_at
        when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(resets_at))
        super().__init__(f"{api}: daily quota used up, resets {when}. Run the same command again to resume.")


@dataclass(frozen=True)
class Limits:
    per_minute: int
    per_day: int | None = None  # None: no daily cap


def next_utc_midnight(now: float) -> float:
    return (int(now) // 86400 + 1) * 86400.0


MARGIN = 60       # wait this long past midnight: the server's day may start a little after ours
EARLY = 300       # a "daily limit" answer this soon after midnight is about yesterday


class Limiter:
    def __init__(self, path: Path, api: str, limits: Limits, clock=time.time, sleep=time.sleep):
        self.path, self.api, self.limits = Path(path), api, limits
        self.clock, self.sleep = clock, sleep
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._tx() as db:
            db.execute("CREATE TABLE IF NOT EXISTS calls(api TEXT, ts REAL, cost INTEGER)")
            db.execute("CREATE INDEX IF NOT EXISTS calls_i ON calls(api, ts)")
            if "refunded" not in [c[1] for c in db.execute("PRAGMA table_info(calls)")]:
                db.execute("ALTER TABLE calls ADD COLUMN refunded INTEGER DEFAULT 0")
            db.execute("CREATE TABLE IF NOT EXISTS server(api TEXT PRIMARY KEY, day INTEGER, remaining_day INTEGER,"
                       " blocked_until REAL)")

    @contextmanager
    def _tx(self):
        db = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")  # serialises every process on the budget
            yield db
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def acquire(self, cost: int = 1) -> int:
        """Block until `cost` units fit in the minute window; raise if the day is spent. Returns a ticket."""
        if cost > self.limits.per_minute:
            raise ValueError(f"cost {cost} can never fit in {self.limits.per_minute}/min")
        while True:
            wait, ticket = self._try(cost)
            if wait <= 0:
                return ticket
            self.sleep(wait)

    def _try(self, cost: int) -> tuple[float, int]:
        now = self.clock()
        day = int(now) // 86400
        with self._tx() as db:
            row = db.execute("SELECT day, remaining_day, blocked_until FROM server WHERE api=?", (self.api,)).fetchone()
            srv_day, srv_left, blocked = row or (None, None, None)
            if blocked and blocked > now:
                if blocked - now > 120:
                    raise DailyQuotaExhausted(self.api, blocked)
                return blocked - now, 0
            if self.limits.per_day is not None:
                used = self._used(db, day)
                left = self.limits.per_day - used
                if srv_day == day and srv_left is not None:
                    left = min(left, srv_left)
                if left < cost:
                    raise DailyQuotaExhausted(self.api, next_utc_midnight(now) + MARGIN)
            window = db.execute("SELECT ts, cost FROM calls WHERE api=? AND ts>? ORDER BY ts", (self.api, now - 60)).fetchall()
            over = sum(c for _, c in window) + cost - self.limits.per_minute
            if over > 0:
                for ts, c in window:  # wait for enough of the oldest calls to age out
                    over -= c
                    if over <= 0:
                        return max(ts + 60 - now, 0) + 0.01, 0
            ticket = db.execute("INSERT INTO calls(api,ts,cost) VALUES(?,?,?)", (self.api, now, cost)).lastrowid
            if srv_day == day and srv_left is not None:
                db.execute("UPDATE server SET remaining_day=remaining_day-? WHERE api=?", (cost, self.api))
            db.execute("DELETE FROM calls WHERE ts<?", (now - 3 * 86400,))
        return 0.0, ticket

    def _used(self, db, day: int) -> int:
        return db.execute("SELECT COALESCE(SUM(cost),0) FROM calls WHERE api=? AND ts>=? AND refunded=0",
                          (self.api, day * 86400.0)).fetchone()[0]

    def refund(self, ticket: int) -> None:
        """The server never counted this call. It stays in the minute window but leaves the daily count."""
        with self._tx() as db:
            row = db.execute("SELECT ts, cost FROM calls WHERE rowid=? AND refunded=0", (ticket,)).fetchone()
            if row:
                db.execute("UPDATE calls SET refunded=1 WHERE rowid=?", (ticket,))
                db.execute("UPDATE server SET remaining_day=remaining_day+? WHERE api=? AND day=?",
                           (row[1], self.api, int(row[0]) // 86400))

    def report(self, remaining_day: int, ticket: int) -> None:
        """Record what the server says is left today. Only ever lowers our own estimate."""
        now = self.clock()
        day = int(now) // 86400
        with self._tx() as db:
            sent = db.execute("SELECT ts FROM calls WHERE rowid=?", (ticket,)).fetchone()
            if not sent or int(sent[0]) // 86400 != day or (remaining_day <= 0 and now - day * 86400 < EARLY):
                return  # the answer is about yesterday
            row = db.execute("SELECT day, remaining_day FROM server WHERE api=?", (self.api,)).fetchone()
            if row and row[0] == day and row[1] is not None:
                remaining_day = min(remaining_day, row[1])
            db.execute("INSERT INTO server(api,day,remaining_day) VALUES(?,?,?) ON CONFLICT(api) DO UPDATE SET"
                       " day=excluded.day, remaining_day=excluded.remaining_day", (self.api, day, remaining_day))

    def refused(self, daily: bool) -> None:
        """The server answered 429. Stop every worker until it makes sense to ask again."""
        now = self.clock()
        if not daily:
            self.block((int(now) // 60 + 1) * 60 + 1)
        elif now % 86400 < EARLY:
            self.block(now + MARGIN)  # its day has not started yet
        else:
            self.block(next_utc_midnight(now) + MARGIN)

    def block(self, until: float) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO server(api,blocked_until) VALUES(?,?) ON CONFLICT(api) DO UPDATE SET"
                       " blocked_until=MAX(COALESCE(blocked_until,0), excluded.blocked_until)", (self.api, until))

    def used_today(self) -> int:
        day = int(self.clock()) // 86400
        with self._tx() as db:
            return self._used(db, day)

    def left_today(self) -> int | None:
        if self.limits.per_day is None:
            return None
        day = int(self.clock()) // 86400
        left = self.limits.per_day - self.used_today()
        with self._tx() as db:
            row = db.execute("SELECT day, remaining_day FROM server WHERE api=?", (self.api,)).fetchone()
        if row and row[0] == day and row[1] is not None:
            left = min(left, row[1])
        return max(left, 0)
