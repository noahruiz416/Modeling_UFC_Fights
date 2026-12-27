"""Predictions written down before the fight, and what happened.

ledger/predictions.csv only ever grows. A new line is added when a prediction, its odds or the start time change, and
nothing is written once the card has started, so the last line for a fight is the one that counts.
"""
import os
from pathlib import Path

import pandas as pd

LEDGER = Path(__file__).resolve().parent.parent / "ledger"
COLUMNS = ["made_at", "starts", "date", "event", "cid", "red_espn", "blue_espn", "red", "blue", "v3", "v2",
           "market", "red_odds", "blue_odds", "book", "trained_through"]
IDS = {c: str for c in ("cid", "red_espn", "blue_espn", "winner", "x", "y")}


def read(name: str, folder: Path = LEDGER) -> pd.DataFrame:
    path = folder / f"{name}.csv"
    cols = {"predictions": COLUMNS, "results": ["cid", "date", "winner", "x", "y"]}[name]
    return pd.read_csv(path, dtype=IDS) if path.exists() else pd.DataFrame(columns=cols)


def _append(name: str, rows: pd.DataFrame, folder: Path) -> int:
    """The old lines are copied as they are and the file is swapped in one step, so a crash can't leave half a line."""
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.csv"
    if len(rows):
        old = path.read_bytes() if path.exists() else b""
        if old:
            rows = rows.reindex(columns=pd.read_csv(path, nrows=0).columns)
        gap = b"\n" if old and not old.endswith(b"\n") else b""
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(old + gap + rows.to_csv(header=not old, index=False, lineterminator="\n").encode())
            f.flush()
            os.fsync(f.fileno())  # without this, a power cut just after the swap could leave an empty file
        os.replace(tmp, path)
    return len(rows)


def add_predictions(rows: list[dict], now: pd.Timestamp, folder: Path = LEDGER) -> int:
    new = pd.DataFrame(rows, columns=COLUMNS)
    new = new[pd.to_datetime(new.starts, utc=True) > now]
    old = read("predictions", folder).drop_duplicates("cid", keep="last").set_index("cid")
    same = ["starts", "red_espn", "blue_espn", "v3", "market", "red_odds", "blue_odds"]
    seen = {c: tuple(map(str, r)) for c, r in zip(old.index, old[same].astype(object).where(old[same].notna(), None).values)}
    key = [tuple(map(str, r)) for r in new[same].astype(object).where(new[same].notna(), None).values]
    # A later start on the same day, given once the first one has passed, does not open the card again
    begun = set(zip(old.index, old.date.where(pd.to_datetime(old.starts, utc=True) <= now)))
    changed = [seen.get(c) != k and (c, d) not in begun for c, d, k in zip(new.cid, new.date, key)]
    return _append("predictions", new[changed].assign(made_at=now.isoformat(timespec="seconds")), folder)


def add_results(done: pd.DataFrame, folder: Path = LEDGER) -> int:
    predicted, have = set(read("predictions", folder).cid), set(read("results", folder).cid)
    return _append("results", done[done.cid.isin(predicted) & ~done.cid.isin(have)], folder)


def scored(folder: Path = LEDGER) -> pd.DataFrame:
    """The last prediction for each fight joined to its result. red_won is null until there is a winner."""
    p = read("predictions", folder)
    p = p[pd.to_datetime(p.made_at, utc=True) < pd.to_datetime(p.starts, utc=True)].drop_duplicates("cid", keep="last")
    r = read("results", folder).reindex(columns=["cid", "winner", "x", "y"])
    d = p.merge(r.assign(done=True), on="cid", how="left")
    d["done"] = d.done.eq(True)
    d["red_won"] = (d.winner == d.red_espn).astype(float).where(d.winner.notna())
    # A late replacement: the fight that was predicted never took place, whoever won
    swapped = d.x.notna() & pd.Series([{r.x, r.y} != {r.red_espn, r.blue_espn} for r in d.itertuples()], d.index, bool)
    swapped |= d.winner.notna() & (d.winner != d.red_espn) & (d.winner != d.blue_espn)
    d.loc[swapped, ["red_won", "done"]] = [None, False]
    return d.drop(columns=["x", "y"])
