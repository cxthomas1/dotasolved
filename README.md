# Dota Solved

Best-supported Dota 2 builds per hero and position, from high-rank ranked matches.

    pip install -r requirements.txt
    python -m dotasolved run

Then open `site/index.html`. The pull stops when the free daily quota is used up; run the same command again
to go on where it stopped, or use `run --wait` to let it finish by itself. No key is needed. To go faster, copy
`.env.example` to `.env` and add an OpenDota key ($0.01 per 100 calls).

How it works and why is in [CLAUDE.md](CLAUDE.md). Match data: [OpenDota](https://www.opendota.com).
