"""ESPN's public feed: careers outside the UFC, betting odds and announced cards.

Three small tables are kept in data/espn so an update only downloads what is new:
  athletes.csv  ESPN id and our fighter_id
  bouts.csv     every fight outside the numbered/Fight Night cards, including Contender Series and TUF
  odds.csv      opening and latest moneyline per UFC fight, from one bookmaker
ESPN's own win-loss records are never used. They show today's record on old fights.
"""
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from .clean import _key

SITE = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"
CORE = "https://sports.core.api.espn.com/v2/sports/mma/"
WORKERS = 6
RECHECK = 60  # days
BOUTS = ["cid", "event", "org", "date", "x", "y", "x_win"]
ODDS = ["cid", "date", "red_id", "blue_id", "book", "red_ml", "blue_ml", "red_open", "blue_open"]
# Best single line for a fair price, in order. "Live Odds" books move during the fight, so they are out.
BOOKS = ["DraftKings", "ESPN BET", "Consensus", "Caesars Sportsbook (NJ)", "Bet365", "Unibet"]

_session = requests.Session()
_session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=WORKERS))


def _check_clock(sent: str | None) -> None:
    """A slow clock would let the ledger take predictions after the first fight. A cached page has an older time, which is fine."""
    late = pd.Timestamp(sent) - pd.Timestamp.now(tz="UTC") if sent else pd.Timedelta(0)
    if late > pd.Timedelta(minutes=2):
        raise ValueError(f"This computer's clock is {late.total_seconds() / 60:.0f} minutes slow. Set it and run the update again")


def get(url: str, **params):
    """JSON, or None when ESPN has no such page. Anything else that keeps failing is an error."""
    for attempt in range(4):
        try:
            r = _session.get(url.replace("http://", "https://"), params=params, timeout=40)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            _check_clock(r.headers.get("Date"))
            return r.json()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def _many(fn, items):
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(fn, items))


PLAIN = str.maketrans({"ł": "l", "Ł": "l", "ø": "o", "Ø": "o", "đ": "d", "Đ": "d", "ı": "i", "ß": "ss", "æ": "ae", "Æ": "ae"})  # no accent to strip


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s).translate(PLAIN)).encode("ascii", "ignore").decode()
    return re.sub("[^a-z]", "", s.lower())


def day(s) -> pd.Timestamp:
    """Feed times are UTC; the card's date is the US evening."""
    return (pd.Timestamp(s).tz_localize(None) - pd.Timedelta(hours=5)).normalize()


def side_show(name: str) -> str | None:
    if "Contender" in name:
        return "dwcs"
    return "tuf" if "Ultimate Fighter" in name and "Finale" not in name else None


def scoreboard(start, end) -> list[dict]:
    r = get(SITE, dates=f"{start:%Y%m%d}-{end:%Y%m%d}", limit=400) or {}
    return [e for e in r.get("events", []) if e.get("competitions")]


def _read(path: Path, cols) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, dtype={c: str for c in ("cid", "event", "x", "y", "espn_id", "red_id", "blue_id")})
    return df.assign(date=pd.to_datetime(df.date)) if "date" in df else df


def load(folder: Path) -> dict:
    return {"athletes": _read(folder / "athletes.csv", ["espn_id", "fighter_id"]),
            "bouts": _read(folder / "bouts.csv", BOUTS), "odds": _read(folder / "odds.csv", ODDS)}


def save(folder: Path, t: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    keys = {"athletes": ["espn_id"], "bouts": ["date", "cid"], "odds": ["date", "cid"]}
    for name, k in keys.items():
        tmp = folder / f"{name}.tmp"  # these take a long time to download, so never leave one half written
        t[name].sort_values(k).to_csv(tmp, index=False)
        os.replace(tmp, folder / f"{name}.csv")


def match(events: list[dict], fights: pd.DataFrame) -> dict[str, str]:
    """ESPN athlete id -> our fighter_id, by finding the same fight on the same date."""
    by = defaultdict(list)
    for r in fights.itertuples():
        for d in (-1, 0, 1):
            by[r.date + pd.Timedelta(days=d)].append(r)
    votes = defaultdict(Counter)
    for e in events:
        for c in e["competitions"]:
            k = c.get("competitors", [])
            if len(k) != 2:
                continue
            n = [norm(x["athlete"].get("displayName", "")) for x in k]
            for r in by.get(day(e["date"]), []):
                ours = norm(r.fighter_1), norm(r.fighter_2)
                for p, q in ((0, 1), (1, 0)):
                    if n[p] == ours[0] or n[q] == ours[1]:
                        votes[k[p]["id"]][r.fighter_1_id] += 1
                        votes[k[q]["id"]][r.fighter_2_id] += 1
    return {a: v.most_common(1)[0][0] for a, v in votes.items()}


def _bout(cid, event, org, date, sides) -> list | None:
    if len(sides) != 2 or sides[0][0] == sides[1][0]:
        return None
    (x, wx), (y, wy) = sides
    res = 0.5 if (wx is True) == (wy is True) else float(wx is True)  # draws and no contests
    return [str(cid), str(event), org, day(date), str(x), str(y), res]


def _card(ref: str) -> list:
    e = get(CORE + "leagues/" + ref)
    org, eid = ref.split("/")[0], ref.split("/")[-1]
    if not e:
        return []
    return [_bout(c["id"], eid, org, c["date"], [(k["id"], k.get("winner")) for k in c.get("competitors", [])])
            for c in e.get("competitions", [])]


def _log(athlete: str) -> list[str]:
    r = get(CORE + f"athletes/{athlete}/eventlog", limit=200)
    refs = (i["event"]["$ref"] for i in (r or {}).get("events", {}).get("items", []) if i.get("played"))
    return [u.split("leagues/")[1].split("?")[0] for u in refs]


def update_careers(t: dict, events: list[dict], fights: pd.DataFrame) -> int:
    """Read the logs of anyone on these cards and download the outside cards we have not seen."""
    ids = match(events, fights)
    a = t["athletes"].set_index("espn_id")
    # Fighters without a profile get a placeholder id, which changes once the source adds the profile
    now = {f"unlisted-{_key(n)}": i for s in "12" for n, i in zip(fights[f"fighter_{s}"], fights[f"fighter_{s}_id"])}
    a["fighter_id"] = [now.get(i, i) for i in a.fighter_id]
    on_card = {k["id"] for e in events for c in e["competitions"] for k in c.get("competitors", [])
               if "TBA" not in k["athlete"].get("displayName", "")}
    for x in on_card:
        old = a.fighter_id.get(x) if x in a.index else None
        new = a.loc[x, "fighter_id"] = ids.get(x, old)
        if pd.notna(old) and new != old:  # their history is now split in two
            print(f"ESPN athlete {x} was {old} and is now {new}. If the source spelled the name differently, add it to ALIASES in clean.py")
    logs = _many(_log, sorted(on_card))
    b = t["bouts"]  # a card read before its results were in looks like all draws, so read it again for a while
    have = set(b.event) - set(b.event[(b.x_win == .5) & (b.date > pd.Timestamp.today() - pd.Timedelta(days=RECHECK))])
    refs = {r for log in logs for r in log if not r.startswith("ufc/")}
    new = sorted(r for r in refs if r.split("/")[-1] not in have)
    rows = [b for card in _many(_card, new) for b in card if b]
    for e in events:  # Contender Series and The Ultimate Fighter sit in ESPN's UFC league
        org = side_show(e["name"])
        for c in e["competitions"] if org else []:
            if c["status"]["type"].get("completed"):
                b = _bout(c["id"], e["id"], org, e["date"], [(k["id"], k.get("winner")) for k in c["competitors"]])
                rows += [b] if b else []
    t["athletes"] = a.reset_index()
    if rows:
        t["bouts"] = pd.concat([t["bouts"], pd.DataFrame(rows, columns=BOUTS)]).drop_duplicates("cid", keep="last")
    return len(rows)


def _american(x):
    if x in (None, "", "OFF"):
        return None
    x = 100.0 if str(x).upper() == "EVEN" else float(x)
    return x if abs(x) >= 100 else None


def _odds(args) -> list:
    eid, date, cid, red, blue = args
    r = get(CORE + f"leagues/ufc/events/{eid}/competitions/{cid}/odds") or {}
    rows = []
    for i in r.get("items", []):
        if "Live" in i["provider"]["name"]:
            continue
        line = {}
        for s in ("homeAthleteOdds", "awayAthleteOdds"):
            o = i.get(s) or {}
            who = (o.get("athlete") or {}).get("$ref", "").split("athletes/")[-1].split("?")[0]
            ml = lambda k: ((o.get(k) or {}).get("moneyLine") or {}).get("american")
            line[who] = (_american(ml("close")) or _american(o.get("moneyLine")), _american(ml("open")))
        if red in line and blue in line and line[red][0] and line[blue][0]:
            rows.append([cid, date, red, blue, i["provider"]["name"], line[red][0], line[blue][0],
                         line[red][1], line[blue][1]])
    return rows


def update_odds(t: dict, events: list[dict]) -> int:
    jobs = [(e["id"], day(e["date"]), c["id"], *(k["id"] for k in sorted(c["competitors"], key=lambda k: k.get("order", 0))))
            for e in events if not side_show(e["name"]) for c in e["competitions"] if len(c.get("competitors", [])) == 2]
    rows = [r for rs in _many(_odds, jobs) for r in rs]
    if rows:  # keep the old line when a book has taken it down
        t["odds"] = pd.concat([t["odds"], one_book(pd.DataFrame(rows, columns=ODDS))]).drop_duplicates("cid", keep="last")
    return len(rows)


def one_book(odds: pd.DataFrame) -> pd.DataFrame:
    o = odds[odds.book.isin(BOOKS)]
    return o.iloc[o.book.map(BOOKS.index).argsort(kind="stable")].drop_duplicates("cid")


def implied(ml):
    ml = pd.to_numeric(ml)
    return (100 / (ml + 100)).where(ml > 0, -ml / (100 - ml))


def decimal(ml):
    ml = pd.to_numeric(ml)
    return (1 + ml / 100).where(ml > 0, 1 - 100 / ml)


def market(t: dict) -> pd.DataFrame:
    """Red's implied probability from the odds, normalized to remove the bookmaker's margin."""
    o = t["odds"].copy()
    r, b = implied(o.red_ml), implied(o.blue_ml)
    o["p_red"], o["red_dec"], o["blue_dec"] = r / (r + b), decimal(o.red_ml), decimal(o.blue_ml)
    return o[(r + b - 1).between(-0.02, 0.15)]  # anything else is a broken line


def add_market(m: pd.DataFrame, t: dict) -> pd.DataFrame:
    """market_ columns on the training table. For comparison only: the model never sees them."""
    ours = t["athletes"].dropna(subset="fighter_id").set_index("espn_id").fighter_id
    line = {}
    for r in market(t).itertuples():
        x, y = ours.get(r.red_id), ours.get(r.blue_id)
        for d in (-1, 0, 1):
            when = r.date + pd.Timedelta(days=d)
            line.setdefault((x, y, when), (r.p_red, r.red_dec, r.blue_dec))
            line.setdefault((y, x, when), (1 - r.p_red, r.blue_dec, r.red_dec))
    got = [line.get(k, (None,) * 3) for k in zip(m.a_id, m.b_id, m.date)]
    cols = ["market_a_win", "market_a_odds", "market_b_odds"]
    return m.assign(**dict(zip(cols, pd.DataFrame(got, index=m.index, columns=cols, dtype=float).T.values)))
