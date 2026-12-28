"""One pass of the loop: new data in, old predictions scored, new predictions saved, app data rewritten."""
import json

import pandas as pd

from . import export, store
from .collect import apps, espn, upcoming
from .modeling import archetypes, experiments
from .tracking import db, ledger

BACK, AHEAD = 45, 90  # days of cards to re-read each time


def fetch_espn(data_dir, today: pd.Timestamp, fights: pd.DataFrame) -> tuple[list, dict]:
    folder = data_dir / "espn"
    t, days = espn.load(folder), lambda n: pd.Timedelta(days=n)
    first = pd.Timestamp("2001-01-01") if t["athletes"].empty else today - days(BACK)
    # Go further back for cards with no results at all. One fight missing from a scored card was called off.
    p, done = ledger.read("predictions").drop_duplicates("cid", keep="last"), ledger.read("results")
    late = p[~p.cid.isin(done.cid) & ~p.date.isin(done.date)]
    first = min(first, pd.to_datetime(late.date).min()) if len(late) else first
    spans = pd.date_range(first, today + days(AHEAD), freq="180D")
    events = {e["id"]: e for s in spans for e in espn.scoreboard(s, min(s + days(180), today + days(AHEAD)))}
    events = list(events.values())
    report = {"cards_read": len(events), "outside_fights": espn.update_careers(t, events, fights),
              "odds_lines": espn.update_odds(t, events)}
    espn.save(folder, t)
    return events, report


@store.only_one()
def run(download: bool = True, on_store=None) -> dict:
    """on_store is called with the new data once everything is saved."""
    now = pd.Timestamp.now(tz="UTC")
    today = (now - pd.Timedelta(hours=5)).tz_localize(None).normalize()
    base = store.build(download=download, rate=False)
    events, report = fetch_espn(store.DATA_DIR, today, base.tables["fights"])
    if not events:  # there are always some, and going on would empty the page of upcoming cards
        raise ValueError("ESPN returned no UFC cards, so nothing was changed")
    done = upcoming.confirm(upcoming.results(events), base.tables["fights"], espn.load(store.DATA_DIR / "espn")["athletes"])
    report["new_results"] = ledger.add_results(done)
    st = store.build(download=False, refresh_ratings=True)
    board, preds = experiments.write(st, store.DATA_DIR / "processed")
    report["other_app_picks"] = apps.update(ledger.LEDGER)
    lines = export.write(st, events, board, preds)
    report["new_predictions"] = ledger.add_predictions(lines, pd.Timestamp.now(tz="UTC"))
    report["scored_so_far"] = export.write_ledger()
    d = ledger.scored()
    d = d[d.red_won.notna()]
    for p in ("v3", "v2", "market"):
        k = d[d[p].notna()]
        report[f"live_{p}"] = f"{((k[p] > .5) == (k.red_won == 1)).sum()} of {len(k)}"
    report["results_through"] = st.model["trained_through"]
    report["database"] = db.sync(st, archetypes.describe(st.tables["fighter_fights"]))
    if on_store:
        on_store(st)
    print(json.dumps(report, indent=2))
    return report
