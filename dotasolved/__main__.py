"""python -m dotasolved <command>"""
from __future__ import annotations

import argparse
import time

from . import config


def main(argv=None):
    p = argparse.ArgumentParser(prog="dotasolved", description="Best-supported Dota 2 builds from high-rank ranked games")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="pull data (resumes where it stopped), then build the page")
    r.add_argument("--max-matches", type=int, help="stop after this many matches in this run")
    r.add_argument("--focus", action="store_true", help="stop when the focus heroes (FOCUS in config.py) have enough games")
    r.add_argument("--wait", action="store_true", help="when the daily quota runs out, sleep until it resets and go on")
    sub.add_parser("build", help="rebuild the page from data already on disk, without network")
    sub.add_parser("status", help="show progress and the estimate for full coverage")
    sub.add_parser("constants", help="refresh item, hero and patch constants from npm")
    sub.add_parser("icons", help="download the pictures of heroes, items and abilities, which build then puts inside the page")
    a = p.parse_args(argv)
    config.load_env()

    if a.cmd == "constants":
        from . import constants
        c = constants.write()
        print(c["source"], c["patch"]["latest"])
        if c["patch"]["latest"] != config.PATCH:
            print(f"New patch: update PATCH and PATCH_START in config.py (now {config.PATCH}).")
        return
    if a.cmd == "icons":
        from . import icons
        got = icons.download()
        print(", ".join(f"{len(v)} {k}" for k, v in got.items()))
        for k in ("missing", "failed"):
            if got[k]:
                print(f"{k}: {', '.join(got[k][:40])}{' ...' if len(got[k]) > 40 else ''}")
        print("Now run `python -m dotasolved build`, so that the page uses them.")
        return
    from .opendota import Crawler, make_client
    from .store import Store
    store = Store(config.DATA / "state.sqlite")
    crawler = Crawler(make_client(), store)
    if a.cmd == "status":
        print(store.counts()); print(crawler.estimate())
        return
    from .page import write_page
    while a.cmd == "run":
        print(crawler.run(a.max_matches, a.focus), flush=True)
        if not (a.wait and crawler.resume_at):
            break
        resume_at = crawler.resume_at
        if store.counts().get("ok"):
            print(write_page(store, crawler), flush=True)  # a page to read while waiting
        time.sleep(max(resume_at - time.time(), 0))
    if a.cmd == "build":
        crawler.renormalize()
    print(write_page(store, crawler))


if __name__ == "__main__":
    main()
