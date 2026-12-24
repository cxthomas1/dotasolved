"""Every API response, kept on disk as gzip JSON. A cached response is never fetched again."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
import time
import zlib
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

SECRET_PARAMS = {"api_key"}


def canonical(url: str) -> str:
    """The URL without secrets and with sorted parameters, so keys never reach the disk."""
    p = urlsplit(url)
    q = sorted((k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if k not in SECRET_PARAMS)
    return urlunsplit((p.scheme, p.netloc, p.path, urlencode(q), ""))


class Cache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, url: str) -> Path:
        h = hashlib.sha256(canonical(url).encode()).hexdigest()
        return self.root / h[:2] / f"{h}.json.gz"

    def get(self, url: str) -> dict | None:
        """{'url','status','fetched_at','body'} or None."""
        try:
            with gzip.open(self.path(url), "rt", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (EOFError, OSError, ValueError, zlib.error):
            return None  # damaged entry: fetch it again

    def has(self, url: str) -> bool:
        return self.path(url).exists()

    def put(self, url: str, status: int, body) -> dict:
        entry = {"url": canonical(url), "status": status, "fetched_at": int(time.time()), "body": body}
        path = self.path(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as raw, gzip.open(raw, "wt", encoding="utf-8", compresslevel=6) as f:
                json.dump(entry, f, separators=(",", ":"))
            os.replace(tmp, path)  # atomic: an interrupted run never leaves half a file
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return entry
