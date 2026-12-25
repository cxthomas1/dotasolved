"""Settings. Every threshold the method uses is here, so the page and the docs can quote it."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DOTASOLVED_DATA", ROOT / "data"))
SITE = ROOT / "site"

# --- match filter -----------------------------------------------------------
# FIXED BY THE OWNER: ask before changing the data source, the rank floor or ranked-only.
PATCH = "7.42a"
PATCH_START = 1795564800  # 2026-11-25 00:00 UTC. 7.42a went live on 24 Nov at 23:39 UTC
LOBBY_RANKED = 7        # ranked matchmaking only
MODE_ALL_DRAFT = 22     # ranked All Pick; turbo (23) and everything else is dropped
MIN_RANK = 75           # average rank of the match. OpenDota's average tops out at 75: ten Immortals (80)
                        # and ten Divine 5 (75) both give 75, so this is "Divine 5 / Immortal lobbies"
MIN_RANKED_PLAYERS = 2  # players whose rank OpenDota knows, so the average is not one person
MIN_DURATION = 600      # seconds; shorter games are remakes and early abandons

# --- what counts as an answer -----------------------------------------------
POSITION_SHARE = 0.10   # a position is "commonly played" from this share of the hero's games
MIN_MATCHES = 200       # below this no verdicts at all
MIN_DECISIONS = 100     # games that reached the decision; below this: not enough data
MIN_PICKS = 30          # games with the recommended option; below this: not enough data
MIN_PLAYERS = 10        # different players behind the recommended option; below this: not enough data
MIN_OPTION = 15         # options seen fewer times are pooled into "other"
SWITCH_PROB = 0.90      # needed to recommend something other than the most common pick
HIGH_PROB = 0.95        # needed against every alternative for "high". At 0.90, luck alone passes too often
MUCH = 0.05             # "no alternative is much better": the games rule out a gain of 5 points
TREND_Z = 3.5           # an option whose popularity moves by more than luck during the patch
TREND_DAYS = 7          # if another option clearly leads in the last days, that is the common pick
CRED = 0.90             # width of the credible intervals shown
TARGET_GAMES = 500      # matches wanted per hero
FOCUS_GAMES = 1000      # and for the focus heroes

# --- crawl order ------------------------------------------------------------
# Finished first; every other hero follows. One often-picked hero per position, 1 to 5, then heroes the owner asked for.
# The one furthest from its target is always next, so a new name here catches up first.
FOCUS = ["Sven", "Void Spirit", "Sand King", "Rubick", "Lion", "Juggernaut", "Bristleback"]
WORKERS, WORKERS_KEYED = 4, 24  # parallel downloads; the limiter is shared, so this only hides latency

# --- OpenDota ---------------------------------------------------------------
OPENDOTA = "https://api.opendota.com/api"
FREE = (55, 2950)       # per minute, per UTC day. The published limits are 60 and 3,000
KEYED = (1200, None)    # with a key: /metadata says 3,000 a minute, no daily cap, $0.01 per 100 calls


def load_env(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader. Real environment variables win."""
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))
