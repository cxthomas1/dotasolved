"""Local progress: which matches are known, which were fetched and what became of them."""
from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path


class Store:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS matches(id INTEGER PRIMARY KEY, start INTEGER, rank REAL,"
                        " heroes TEXT, parsed INTEGER, status TEXT, rec BLOB)")
        self.db.execute("CREATE TABLE IF NOT EXISTS steps(name TEXT PRIMARY KEY, value TEXT)")

    def add_listed(self, rows: list[tuple]) -> None:
        """rows: (id, start, rank, hero ids)"""
        self.db.execute("BEGIN")
        self.db.executemany("INSERT OR IGNORE INTO matches(id,start,rank,heroes) VALUES(?,?,?,?)",
                            [(i, s, r, json.dumps(h)) for i, s, r, h in rows])
        self.db.execute("COMMIT")

    def mark_parsed(self, ids: list[int]) -> int:
        self.db.execute("BEGIN")
        n = self.db.executemany("UPDATE matches SET parsed=1 WHERE id=? AND parsed IS NULL", [(i,) for i in ids]).rowcount
        self.db.execute("COMMIT")
        return n

    def finish(self, mid: int, status: str, rec: dict | None = None) -> None:
        blob = gzip.compress(json.dumps(rec, separators=(",", ":")).encode(), 5) if rec else None
        self.db.execute("UPDATE matches SET status=?, rec=?, parsed=CASE WHEN ?='ok' THEN 1 ELSE parsed END WHERE id=?",
                        (status, blob, status, mid))

    def todo(self, parsed_only: bool) -> list[tuple[int, list[int]]]:
        q = "SELECT id, heroes FROM matches WHERE status IS NULL" + (" AND parsed=1" if parsed_only else "")
        return [(i, json.loads(h)) for i, h in self.db.execute(q + " ORDER BY id DESC")]

    def records(self):
        for (blob,) in self.db.execute("SELECT rec FROM matches WHERE status='ok' ORDER BY id"):
            yield json.loads(gzip.decompress(blob))

    def counts(self) -> dict[str, int]:
        return dict(self.db.execute("SELECT COALESCE(status, CASE parsed WHEN 1 THEN 'queued' ELSE 'listed' END), COUNT(*)"
                                    " FROM matches GROUP BY 1"))

    def get(self, name: str, default=None):
        row = self.db.execute("SELECT value FROM steps WHERE name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, name: str, value) -> None:
        self.db.execute("INSERT INTO steps VALUES(?,?) ON CONFLICT(name) DO UPDATE SET value=excluded.value",
                        (name, json.dumps(value)))
