# Dota Solved

Best-supported Dota 2 builds per hero and position, from ranked matches at Divine 5 and Immortal.

Needs Python 3.11 or newer.

    pip install -r requirements.txt
    python -m dotasolved run

Then open `site/index.html`. For a page that carries its own pictures, run `python -m dotasolved icons` once and
`python -m dotasolved build` after it. The page is then one file that works anywhere, also on a phone.

The first day on the free quota fetches about 2,700 matches in an hour. That fills
most of the plan for five focus heroes and gives first items for about half of the others. The page needs 200 matches
before it recommends anything.

The pull stops when the daily quota is used up. Run the same command again to go on where it stopped, or use
`run --wait` to let it finish by itself. Full coverage takes about four days free, or under an hour with a key.
No key is needed. To use one, copy `.env.example` to `.env` and add an OpenDota key ($0.01 per 100 calls).

How it works and why is in [CLAUDE.md](CLAUDE.md). Match data: [OpenDota](https://www.opendota.com).
