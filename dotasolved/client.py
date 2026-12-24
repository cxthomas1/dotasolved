"""Cached, rate-limited HTTP. The only module that touches the network."""
from __future__ import annotations

import random
import time

import requests

from .cache import Cache
from .limiter import Limiter, next_utc_midnight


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
            self.limiter.acquire(cost)
            try:
                r = self.http.get(url, headers=headers, timeout=60)
            except requests.RequestException as e:
                last = type(e).__name__
                self.sleep(min(60, 2 ** attempt) + random.random())
                continue
            left = r.headers.get("X-Rate-Limit-Remaining-Day")
            if left is not None and left.lstrip("-").isdigit():
                self.limiter.report(max(int(left), 0))
            if r.status_code == 429:
                now = time.time()
                daily = "daily" in r.text.lower()
                self.limiter.block(next_utc_midnight(now) if daily else (int(now) // 60 + 1) * 60 + 1)
                last = "429"
                continue  # acquire() now waits, or raises DailyQuotaExhausted
            if r.status_code == 404:
                self.cache.put(url, 404, None)
                self.fetched += 1
                return None
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                self.sleep(min(60, 2 ** attempt * 2) + random.random())
                continue
            if r.status_code != 200:
                raise ApiError(r.status_code, self.base + path, r.text[:200])
            body = r.json()
            self.cache.put(url, 200, body)
            self.fetched += 1
            return body
        raise ApiError(0, self.base + path, f"gave up after {self.retries} tries, last: {last}")
