"""Predictions written down before the fight, and what happened.

ledger/predictions.csv only ever grows. A new line is added when a prediction, its odds or the start time change, and
nothing is written once the card has started, so the last line for a fight is the one that counts.
"""
from pathlib import Path

import pandas as pd

LEDGER = Path(__file__).resolve().parent.parent / "ledger"
COLUMNS = ["made_at", "starts", "date", "event", "cid", "red_espn", "blue_espn", "red", "blue", "v3", "v2",
           "market", "red_odds", "blue_odds", "book", "trained_through"]
IDS = {c: str for c in ("cid", "red_espn", "blue_espn", "winner")}


def read(name: str, folder: Path = LEDGER) -> pd.DataFrame:
    path = folder / f"{name}.csv"
    cols = {"predictions": COLUMNS, "results": ["cid", "date", "winner"]}[name]
    return pd.read_csv(path, dtype=IDS) if path.exists() else pd.DataFrame(columns=cols)


def _append(name: str, rows: pd.DataFrame, folder: Path) -> int:
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.csv"
    if len(rows):
        rows.to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(rows)


def add_predictions(rows: list[dict], now: pd.Timestamp, folder: Path = LEDGER) -> int:
    new = pd.DataFrame(rows, columns=COLUMNS)
    new = new[pd.to_datetime(new.starts, utc=True) > now]
    old = read("predictions", folder).drop_duplicates("cid", keep="last").set_index("cid")
    same = ["starts", "red_espn", "blue_espn", "v3", "market", "red_odds", "blue_odds"]
    seen = {c: tuple(map(str, r)) for c, r in zip(old.index, old[same].astype(object).where(old[same].notna(), None).values)}
    key = [tuple(map(str, r)) for r in new[same].astype(object).where(new[same].notna(), None).values]
    changed = [seen.get(c) != k for c, k in zip(new.cid, key)]
    return _append("predictions", new[changed].assign(made_at=now.isoformat(timespec="seconds")), folder)


def add_results(done: pd.DataFrame, folder: Path = LEDGER) -> int:
    predicted, have = set(read("predictions", folder).cid), set(read("results", folder).cid)
    return _append("results", done[done.cid.isin(predicted) & ~done.cid.isin(have)], folder)


def scored(folder: Path = LEDGER) -> pd.DataFrame:
    """The last prediction for each fight joined to its result. red_won is null until there is a winner."""
    p = read("predictions", folder)
    p = p[pd.to_datetime(p.made_at, utc=True) < pd.to_datetime(p.starts, utc=True)].drop_duplicates("cid", keep="last")
    d = p.merge(read("results", folder)[["cid", "winner"]].assign(done=True), on="cid", how="left")
    d["done"] = d.done.eq(True)
    d["red_won"] = (d.winner == d.red_espn).astype(float).where(d.winner.notna())
    d.loc[d.winner.notna() & (d.winner != d.red_espn) & (d.winner != d.blue_espn), ["red_won", "done"]] = [None, False]
    return d
