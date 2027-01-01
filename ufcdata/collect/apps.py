"""Other UFC prediction apps.

AgentMMA lists its recent graded picks, so those are saved to ledger/other_apps.csv and compared fight by
fight. It publishes them after the card, so we can't tell when they were made. The rest only publish a
season total, kept by hand or read from the home page in ledger/published.csv.
"""
import html
import re
from pathlib import Path

import pandas as pd
import requests

from . import espn

URL = "https://agentmma.com/ai-results"
FIGHTIQ = "https://fightiq-landing.pages.dev/"
# The page is someone else's. Without these limits, one that never closes a tag takes hours to read
LONGEST = 5_000_000
MARK = re.compile(r'<p class="text-base[^>]{0,300}>(.{0,300}?)</p><p class="text-sm[^>]{0,300}>(\w{1,20} \d{1,2}, \d{4})</p>'
                  r'|<div data-fight=""([^>]{0,3000})>|Model score (?:<!-- -->)?(\d{1,3})')


def parse(page: str) -> pd.DataFrame:
    rows, event = [], None
    for m in MARK.finditer(page[:LONGEST]):
        if m[1]:
            event = html.unescape(m[1]), str(pd.Timestamp(m[2]).date())
        elif m[3] and event:
            d = dict(re.findall(r'data-([\w-]+)="([^"]*)"', html.unescape(m[3])))
            rows.append({"app": "AgentMMA", "date": event[1], "event": event[0], "a": d["fighter1"], "b": d["fighter2"],
                         "pick": d["predicted-winner"], "score": None})
        elif m[4] and rows and rows[-1]["score"] is None:
            rows[-1]["score"] = int(m[4])
    return pd.DataFrame(rows)


def update(folder: Path) -> int:
    """Add picks we have not saved. An app that is down or has changed its page must not stop the update."""
    path = folder / "other_apps.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    try:
        r = requests.get(URL, timeout=40)
        r.raise_for_status()
        new = pd.concat([old, parse(r.text)]).drop_duplicates(["app", "date", "a", "b"])
        new.to_csv(path, index=False)
    except (requests.RequestException, KeyError, ValueError) as e:
        print(f"AgentMMA not updated: {e}")
        new = old
    try:
        text = requests.get(FIGHTIQ, timeout=40).text
        m = re.search(r"(\d{4}) season: (\d+)-(\d+) \([\d.]+%\) across (\d+) graded picks", text)
        pub = pd.read_csv(folder / "published.csv")
        k = (pub.app == "FightIQ") & (pub.since == f"{m[1]}-01-01")
        if not k.any():
            pub = pd.concat([pub, pd.DataFrame([{"app": "FightIQ", "since": f"{m[1]}-01-01", "source": "https://fightiq.net/"}])])
            k = (pub.app == "FightIQ") & (pub.since == f"{m[1]}-01-01")
        pub.loc[k, ["right", "total", "as_of"]] = [int(m[2]), int(m[4]), str(pd.Timestamp.today().date())]
        pub.astype({"right": int, "total": int}).to_csv(folder / "published.csv", index=False)
    except (requests.RequestException, TypeError) as e:
        print(f"FightIQ not updated: {e}")
    return len(new) - len(old)


def compare(folder: Path, record: pd.DataFrame) -> dict:
    """record: past fights with a_name, b_name, date, a_win (V.3), market_a_win and target_a_win."""
    d = pd.read_csv(folder / "other_apps.csv", parse_dates=["date"])
    look = {(frozenset((espn.norm(r.a_name), espn.norm(r.b_name))), r.date + pd.Timedelta(days=q)): r
            for r in record.itertuples() for q in (-1, 0, 1)}
    fights = []
    for r in d.itertuples():
        f = look.get((frozenset((espn.norm(r.a), espn.norm(r.b))), r.date))
        if f is not None:
            won = f.a_name if f.target_a_win else f.b_name
            side = lambda p: None if pd.isna(p) else bool((p > .5) == (f.target_a_win == 1))
            fights.append({"date": str(r.date.date()), "app": bool(espn.norm(r.pick) == espn.norm(won)), "v3": side(f.a_win),
                           "odds": side(f.market_a_win)})
    F = pd.DataFrame(fights, columns=["date", "app", "v3", "odds"])
    both = F[F.odds.notna()]
    cards = record[record.date.isin(pd.to_datetime(F.date))]
    same = {"n": len(F), "from": F.date.min() if len(F) else None, "cards": int(F.date.nunique()), "card_fights": len(cards),
            "app": int(F.app.sum()), "v3": int(F.v3.sum()), "odds": int(both.odds.sum()), "odds_n": len(both)}
    out = []
    for r in pd.read_csv(folder / "published.csv").itertuples():
        w = record[(record.date >= r.since) & (record.date <= r.as_of)]
        o = w[w.market_a_win.notna()]
        hit = lambda x, p: float(((x[p] > .5) == (x.target_a_win == 1)).mean()) if len(x) else None
        out.append({"app": r.app, "since": r.since, "right": r.right, "total": r.total, "as_of": r.as_of, "source": r.source,
                    "v3": hit(w, "a_win"), "v3_n": len(w), "odds": hit(o, "market_a_win"), "odds_n": len(o)})
    return {"same": same, "published": out}
