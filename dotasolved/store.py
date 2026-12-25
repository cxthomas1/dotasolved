"""Local progress: which matches are known, which were fetched and what became of them."""
from __future__ import annotations

import gzip
import json
import sqlite3
from collections import Counter
from pathlib import Path


class Store:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.folder = Path(path).parent
        self.db = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS matches(id INTEGER PRIMARY KEY, start INTEGER, rank REAL,"
                        " heroes TEXT, status TEXT, rec BLOB)")
        self.db.execute("CREATE TABLE IF NOT EXISTS steps(name TEXT PRIMARY KEY, value TEXT)")

    def add_listed(self, rows: list[tuple]) -> None:
        """rows: (id, start, rank, hero ids)"""
        self.db.execute("BEGIN")
        self.db.executemany("INSERT OR IGNORE INTO matches(id,start,rank,heroes) VALUES(?,?,?,?)",
                            [(i, s, r, json.dumps(h)) for i, s, r, h in rows])
        self.db.execute("COMMIT")

    def finish(self, mid: int, status: str, rec: dict | None = None) -> None:
        blob = gzip.compress(json.dumps(rec, separators=(",", ":")).encode(), 5) if rec else None
        self.db.execute("UPDATE matches SET status=?, rec=? WHERE id=?", (status, blob, mid))

    def todo(self) -> list[tuple[int, list[int], int]]:
        """Listed matches not fetched yet: (id, hero ids, day)."""
        return [(i, json.loads(h), s // 86400) for i, h, s in
                self.db.execute("SELECT id, heroes, start FROM matches WHERE status IS NULL ORDER BY id")]

    def fetched_days(self) -> Counter:
        """Matches fetched so far per day."""
        return Counter(dict(self.db.execute("SELECT start / 86400, COUNT(*) FROM matches WHERE status IS NOT NULL GROUP BY 1")))

    def forget_records(self) -> None:
        """Forget what became of fetched matches. The raw responses stay in the cache."""
        self.db.execute("UPDATE matches SET status=NULL, rec=NULL WHERE status IS NOT NULL")

    def records(self):
        for (blob,) in self.db.execute("SELECT rec FROM matches WHERE status='ok' ORDER BY id"):
            yield json.loads(gzip.decompress(blob))

    def counts(self) -> dict[str, int]:
        return dict(self.db.execute("SELECT COALESCE(status, 'listed'), COUNT(*) FROM matches GROUP BY 1"))

    def get(self, name: str, default=None):
        row = self.db.execute("SELECT value FROM steps WHERE name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, name: str, value) -> None:
        self.db.execute("INSERT INTO steps VALUES(?,?) ON CONFLICT(name) DO UPDATE SET value=excluded.value",
                        (name, json.dumps(value)))
