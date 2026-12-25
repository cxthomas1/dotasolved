# Dota Solved

Finds the best-supported build for every Dota 2 hero in each position they commonly play: starting
items, item order, ability order, talents and neutral items. Every recommendation shows its sample size
and confidence, and says "not enough data" instead of guessing.

## Fixed rules: ask the owner before changing any of these

- **Data source**: OpenDota. All match data comes from its API.
- **Rank floor**: average match rank 75 (Divine 5 or Immortal), at least 2 players of known rank.
- **Ranked only**: lobby type 7, game mode 22 (ranked All Pick). No unranked, turbo or event games.

If the sample is too thin, say so on the page. Do not lower the floor to fill gaps. Design, analysis and
features are open: use judgment, and explain any better method in the reply and here.

## Commands

    pip install -r requirements.txt
    python -m dotasolved run             # pull data (resumes), then build site/index.html
    python -m dotasolved run --wait      # same, but sleeps through daily quota resets until done
    python -m dotasolved run --focus     # stop when the focus heroes are done. To solve a hero, add it to FOCUS in config.py
    python -m dotasolved run --max-matches 100
    python -m dotasolved build           # rebuild the page from disk, no network
    python -m dotasolved status          # progress and time to full coverage
    python -m dotasolved constants       # refresh heroes, items and patch notes from npm
    python -m dotasolved icons           # download hero, item and ability pictures; build puts them inside the page
    python -m pytest -q

`.env` (optional): `OPENDOTA_API_KEY`. Without it the free tier applies.

## Architecture

| File | Job |
|---|---|
| `config.py` | every filter and threshold, and `PATCH` / `PATCH_START` |
| `limiter.py` | one budget in SQLite shared by all processes; server headers win over our count |
| `cache.py`, `client.py` | every response kept as gzip JSON; the only network code |
| `opendota.py` | what to fetch next: focus heroes to 1,000 games, then every hero to 500; the time estimate |
| `normalize.py` | raw match to compact record, or the reason it is dropped. Raise `VERSION` to reread the cache |
| `store.py` | progress in `data/state.sqlite` |
| `baseline.py` | P(win) from gold lead, XP lead, own farm, draft, side, minute |
| `games.py` | what one hero did in one match: item steps, kind of start, ability order |
| `shrink.py` | compares the options at one decision, with partial pooling |
| `builds.py` | defines the decisions and turns fits into verdicts |
| `lists.py` | what players do, without a verdict: later items, the final build, small items, answers to enemy heroes |
| `checks.py` | placebo, detection rate, replication |
| `results.py`, `page.py`, `page.html` | page data, the page |
| `icons.py` | pictures from Valve's server, kept in `data/icons`; not in git, because the artwork is Valve's |

`data/` is not in git and is safe to keep between runs. Never call the API outside `client.py`: parallel
workers and subagents must share the limiter. Never delete `data/cache`; it is the only copy of paid-for calls.

## Data source

OpenDota, because it needs no key, its SQL explorer lists ranked high-rank matches in bulk, and one call
returns purchases with times, gold lead per minute, skill order, neutral crafts and estimated position.

- Free tier: 60 calls a minute, 3,000 a UTC day, per IP. We use 55 and 2,950. A key costs $0.01 per 100 calls.
  Cloud machines share IPs, so others can use up the free quota first. The server's own count wins.
- `/explorer` and parse requests count as 10 calls for the limit, but one for billing. One explorer query
  lists a day: 14,000 to 24,000 matches.
- The next match comes from the day with the smallest share fetched so far, so the patch is covered evenly.
  Twelve days are listed first, then one more per 100 matches.
- Listed matches are fetched directly. All 211 listed matches checked on 23 and 24 Dec had replay data, so
  crossing the list with `/parsedMatches` would cost more than the few misses. Misses are counted on the page.
- `avg_rank_tier` tops out at 75: ten Immortals average to 75. A cutoff of 80 returns nothing.
- No data licence or terms beyond "best effort" were found. We credit OpenDota on the page.
- Games with anyone above about 8,500 MMR are hidden from every public API.
- Dotabuff and Dota2ProTracker refuse automated access. Do not scrape them.
- STRATZ is the fallback if OpenDota goes away. It takes about 10 full matches per request but needs a token
  (`STRATZ_TOKEN`) and the owner's agreement. Its aggregates cannot be corrected for gold lead, and its
  leads are net worth while OpenDota's are gold earned, so never mix the two in one model.

## Method

1. **Decision, not item.** Each choice is scored from the moment it opens: the previous big item for item N,
   5:00 for the first, plain boots for boots, the level for a talent, the craft for a neutral item, 0:00 for
   starting items.
2. **Residual = result minus P(win) at that moment.** This corrects for game length and gold lead at once.
   The model is cross-fitted by match and never sees later game state.
3. **Default to the common pick.** Overrule it only at 90% probability. An option needs 30 games by 10 players
   to be recommended, and 15 to count as a rival.
4. **Two scorings, and both must agree.** Items, boots and maxed abilities are also scored at the minute they are
   finished. The opening score includes the cost of saving up, but it is fooled when players change plan
   because of how the game goes: whoever gets ahead switches to the greedy item. The finish score cannot be
   fooled that way, but ignores the saving. The price: an item that is better only because it comes sooner
   cannot overrule.
5. **Never name a choice after a later purchase.** A finished Yasha is its own step and Manta the next one,
   however fast it came. Merging them made upgrades look 9 to 20 points better than they are.
6. **Partial pooling.** Starts, boots, abilities and talents: each decision has its own spread between options. How common
   each spread is starts from a guess (`GUESS` in `shrink.py`) that the games have hardly changed yet. Talents and the first
   maxed ability are fitted over all of a hero's positions together (correlation 0.8). Items and neutral items:
   effect = item-wide part + this hero's part, both sizes learned. One player's games count for less than separate
   players' games. The page also shows the range without any pooling.
7. **Starts are grouped by shared items.** Exact sets are too rare. Take the common core of all starts, then the
   core of what is left. A start that fits two kinds counts for neither, or the order of sorting decides which looks
   better. Kinds are chosen by popularity only, never by results.
8. **Item steps stop at a split.** A step looks at games that own exactly the items above it. If the pick has under half
   the games and nothing is better, the page shows the options side by side and the steps end. Later items come from
   games that share the build and are a list with times, not advice. Upgrades keep their slot number. Aghanim's Shard,
   Moon Shard and the Scepter blessing take no slot and are no step. When all six slots are full, the page says which
   items were gone at the end of the game, counted only in games that bought them.
   The final build is one real inventory from the longest games that are enough (40 of 50+, 45+, 40+ or 35+ minutes). It is as
   big as the usual one there, and has most in common with all the others. A part or upgrade of an item counts half, and one
   item fills one slot. Exact sets hardly repeat, and adding up the most common items can give a mix nobody held. "In place of"
   needs 3 standard errors and most games without the other: 11 such notes, where shuffled items give 0.25. No advice.
9. **Unfinished items count if the parts fit one option.** That is about one unfinished game in five, and never Blink.
   The rest are left out, and those are mostly losses. Boots count only if the game ended within 3 minutes of the part.
10. **Trend.** The page reports an option whose popularity moves by more than 3.5 standard errors and 10 points. If another
    option leads all the rest by more than luck in the last 7 days, that is the common pick. The win comparison still uses all games.
11. **Grades.** High: beats every alternative at 95%. Medium: the same at 90%, or beats the common pick at 90%, or this
    hero's own games make a 5-point better alternative unlikely (under 10%). Low: cannot separate. Untested: no
    alternative has 30 games. Not enough data: under 100 games at the decision, or no option with 30 games by 10 players.
12. **Checks, all printed on the page.** Calibration on unseen matches. Placebo: picks shuffled, how many common picks
    still get replaced. Detection rate: shuffled picks with a planted gain of 5 or 10 points for one hero, how often it is
    found. Replication: the best-looking option in half the matches is tested in the other half, beside what shuffled picks
    would promise. None of them can see why a player chose an item, so the page also shows how often the two
    scorings disagree. `tests/sim.py` has matches with known item effects, and with players who change plan.

Results are associations, not proof. Players buy in answer to enemy heroes and the model only partly sees it.

**What the sample can settle.** Finding a 5-point gain takes about 5,000 games at one choice, a 10-point gain about 1,500
(simulated: 35% take the better option, found 8 times in 10). At 500 to 1,000 games a page mostly shows what
players do. Do not loosen the thresholds to make it look more decisive. The first version replaced 14 common
picks on the same matches; 2 are left now that luck is measured properly.

**Tried and dropped.** Win chance 10 to 20 minutes later as the outcome: less noise, but the options it picked did not win more.
Letting one earlier item differ in an item step: the next item often just completes the odd one. Switching at 85%: twice the
finds, four times the false alarms.

## Patch facts that break naive tools (7.42a, from 25 Nov 2026)

- Four neutral tiers at 0, 15, 30 and 50 minutes. `dotaconstants` lost the tier field, so tiers are read from craft times.
- Talents have their own points since 7.40; do not count them as skill points. Facets are gone since 7.41.
- `dotaconstants` still has the old XP curve; `constants.py` reads the new one from the patch notes.
- A stack bought at once is one log entry with `charges`. `normalize.py` also handles a clock that starts before
  the horn, abilities with two ids (Kez, Io) and Defiant Shell, which the craft log calls `guardian_shell`.
- A craft without an artifact means the player kept the old one. Each artifact is offered in one game of three.

New patch: run `constants`, update `PATCH` and `PATCH_START`, move `data/` aside, run again.

## Writing style

Short plain sentences in replies, docs and the page. No hype and no unexplained jargon.
