"""Announced UFC cards from ESPN's public scoreboard feed."""
import pandas as pd

from . import espn
from .clean import WEIGHT_LIMITS


def cards(events: list[dict]) -> list[dict]:
    """Cards that have not finished, main event first. In every fight a has the red corner."""
    out = []
    for ev in events:
        if ev["status"]["type"].get("completed") or espn.side_show(ev["name"]):
            continue
        fights = []
        for c in ev["competitions"]:
            k = sorted(c.get("competitors", []), key=lambda x: x.get("order", 0))
            names = [x["athlete"].get("displayName", "TBA") for x in k]
            if len(k) != 2 or any("TBA" in n for n in names):
                continue
            wc = c.get("type", {}).get("abbreviation") or ""
            womens, cls = wc.startswith("W "), wc.removeprefix("W ")
            rounds = c.get("format", {}).get("regulation", {}).get("periods")
            fights.append({"cid": c["id"], "a": names[0], "b": names[1], "a_espn": k[0]["id"], "b_espn": k[1]["id"],
                           "womens": womens, "weight_class": cls, "limit": WEIGHT_LIMITS.get(cls),
                           "rounds": rounds if rounds in (3, 5) else 3})
        if fights:
            fights = fights[::-1]  # the feed lists the main event last
            for i, f in enumerate(fights):
                f["top"] = i < 2
            # The card's own time can be hours after its first fight
            start = min([ev["date"], *(c["date"] for c in ev["competitions"] if c.get("date"))], key=pd.Timestamp)
            # The listed time can be wrong, so look at the fights as well. A cancelled one is neither running nor completed
            types = [x["status"]["type"] for x in (ev, *ev["competitions"])]
            out.append({"event": ev["name"], "date": str(espn.day(ev["date"]).date()), "start": start, "fights": fights,
                        "started": any(t.get("state") == "in" or t.get("completed") is True for t in types)})
    return out


def results(events: list[dict]) -> pd.DataFrame:
    """Finished UFC fights: which ESPN athlete won, or null for a draw or no contest. x and y fought."""
    rows = []
    for ev in events:
        for c in ev["competitions"] if not espn.side_show(ev["name"]) else []:
            if c["status"]["type"].get("completed") and len(c.get("competitors", [])) == 2:
                won = [k["id"] for k in c["competitors"] if k.get("winner") is True]
                rows.append([c["id"], str(espn.day(ev["date"]).date()), won[0] if len(won) == 1 else None,
                             *(k["id"] for k in c["competitors"])])
    return pd.DataFrame(rows, columns=["cid", "date", "winner", "x", "y"])


def confirm(done: pd.DataFrame, fights: pd.DataFrame, athletes: pd.DataFrame) -> pd.DataFrame:
    """Check fights without a winner against our own table, and leave out the ones that are not in it yet.

    ESPN can call a fight finished before it names the winner, or never name one. A saved result is not changed later.
    """
    theirs = {f: e for e, f in zip(athletes.espn_id, athletes.fighter_id) if pd.notna(f)}
    known = {}
    for f in fights[fights.date >= pd.to_datetime(done.date).min() - pd.Timedelta(days=1)].itertuples():
        pair = frozenset((theirs.get(f.fighter_1_id), theirs.get(f.fighter_2_id)))
        known |= {(pair, f.date + pd.Timedelta(days=d)): theirs.get(f.winner_id) for d in (-1, 0, 1)}
    key = [(frozenset((r.x, r.y)), pd.Timestamp(r.date)) for r in done.itertuples()]
    winner = [w if pd.notna(w) else known.get(k) for w, k in zip(done.winner, key)]
    keep = [pd.notna(w) or k in known for w, k in zip(done.winner, key)]
    return done.assign(winner=pd.Series(winner, done.index, object))[pd.Series(keep, done.index, bool)]
