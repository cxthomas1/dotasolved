"""Cached, rate-limited HTTP. The only module that touches the network."""
from __future__ import annotations

import random
import time

import requests

from .cache import Cache
from .limiter import Limiter


class ApiError(RuntimeError):
    def __init__(self, status: int, url: str, detail: str = ""):
        self.status = status
        super().__init__(f"HTTP {status} from {url} {detail}".strip())


class Client:
    def __init__(self, base: str, cache: Cache, limiter: Limiter, api_key: str | None = None,
                 session: requests.Session | None = None, sleep=time.sleep, retries: int = 5):
        self.base, self.cache, self.limiter, self.api_key = base.rstrip("/"), cache, limiter, api_key
        self.http = session or requests.Session()
        self.http.headers["User-Agent"] = "build-stats/0.1"
        self.sleep, self.retries = sleep, retries
        self.fetched = self.cached = 0

    def url(self, path: str, params: dict | None = None) -> str:
        return requests.Request("GET", self.base + path, params=params or {}).prepare().url

    def get(self, path: str, params: dict | None = None, cost: int = 1, refresh: bool = False):
        """The JSON body, from the cache if we have it. 404 returns None and is remembered."""
        url = self.url(path, params)
        if not refresh and (hit := self.cache.get(url)):
            self.cached += 1
            return hit["body"]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last = "no response"
        for attempt in range(self.retries):
            ticket = self.limiter.acquire(cost)
            # The server allows few SQL queries at a time, and each try costs ten calls: wait longer.
            pause = min(60, (10 if cost > 1 else 1) * 2 ** attempt) + random.random()
            try:
                r = self.http.get(url, headers=headers, timeout=60)
            except requests.RequestException as e:
                last = type(e).__name__
                self.limiter.refund(ticket)
                self.sleep(pause)
                continue
            left = r.headers.get("X-Rate-Limit-Remaining-Day", "")
            if left.lstrip("-").isdigit():
                self.limiter.report(max(int(left), 0), ticket)
            elif r.status_code not in (200, 404, 429):
                self.limiter.refund(ticket)  # answered by a proxy in between, so the server never counted it
            if r.status_code == 429:
                self.limiter.refused(daily="daily" in r.text.lower())
                last = "429"
                continue  # acquire() now waits, or raises DailyQuotaExhausted
            if r.status_code == 404:
                self.cache.put(url, 404, None)
                self.fetched += 1
                return None
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                self.sleep(pause)
                continue
            if r.status_code != 200:
                raise ApiError(r.status_code, self.base + path, r.text[:200])
            try:
                body = r.json()
            except ValueError:
                last = "unreadable JSON"
                self.sleep(pause)
                continue
            self.cache.put(url, 200, body)
            self.fetched += 1
            return body
        raise ApiError(0, self.base + path, f"gave up after {self.retries} tries, last: {last}")
