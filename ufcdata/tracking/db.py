"""A single SQLite file that remembers every prediction, your picks, each trained model and how ratings move.

It lives in data/ufc.db unless UFC_DB says otherwise. Predictions are never edited: a new one is a new row, and
only the result is filled in later. Copy the file to back it up.
"""
import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from .. import store
from ..collect import espn

SCHEMA = """
CREATE TABLE models (
  id TEXT PRIMARY KEY, first_used TEXT NOT NULL, trained_through TEXT NOT NULL, trained_on INTEGER NOT NULL,
  weights TEXT NOT NULL);
CREATE TABLE predictions (
  id TEXT PRIMARY KEY, made_at TEXT NOT NULL, source TEXT NOT NULL, app TEXT, cid TEXT, starts TEXT,
  a_id TEXT, b_id TEXT, a TEXT NOT NULL, b TEXT NOT NULL, fight_date TEXT, event TEXT,
  a_win REAL NOT NULL, market REAL, a_odds REAL, b_odds REAL, options TEXT NOT NULL DEFAULT '{}', answer TEXT, model_id TEXT,
  outcome TEXT, method TEXT, fought_on TEXT, fight_id TEXT);
CREATE UNIQUE INDEX one_per_ledger_line ON predictions (cid, made_at) WHERE source = 'card';
CREATE INDEX by_fighters ON predictions (a_id, b_id);
CREATE INDEX by_time ON predictions (made_at);
CREATE TABLE picks (
  id TEXT PRIMARY KEY, prediction_id TEXT NOT NULL UNIQUE REFERENCES predictions (id) ON DELETE CASCADE,
  made_at TEXT NOT NULL, side TEXT NOT NULL CHECK (side IN ('a', 'b')), chance REAL, stake REAL, odds REAL, note TEXT);
CREATE TABLE ratings (
  fighter_id TEXT NOT NULL, day TEXT NOT NULL, rating REAL, archetype TEXT, fit REAL, fights INTEGER,
  PRIMARY KEY (fighter_id, day));
"""
GRADED = ("a", "b")


def path() -> Path:
    return Path(os.environ.get("UFC_DB") or store.DATA_DIR / "ufc.db")


@contextmanager
def connect():
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p, timeout=30, isolation_level=None)
    c.row_factory = sqlite3.Row
    try:
        c.execute("PRAGMA foreign_keys = ON")
        try:
            c.execute("PRAGMA journal_mode = WAL")
        except sqlite3.OperationalError:  # someone else is creating the file and will set it
            pass
        c.execute("BEGIN IMMEDIATE")
        if c.execute("PRAGMA user_version").fetchone()[0] == 0:
            for statement in SCHEMA.split(";\n"):
                if statement.strip():
                    c.execute(statement)
            c.execute("PRAGMA user_version = 1")
        yield c
        c.execute("COMMIT")
    except BaseException:
        if c.in_transaction:
            c.execute("ROLLBACK")
        raise
    finally:
        c.close()


def now() -> str:
    return pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")


def insert(c, table: str, row: dict, how: str = "INSERT") -> int:
    marks = ", ".join("?" * len(row))
    return c.execute(f"{how} INTO {table} ({', '.join(row)}) VALUES ({marks})", list(row.values())).rowcount


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def model_id(m: dict) -> str:
    """The version number plus a fingerprint of the weights, so any retrained model gets its own id."""
    raw = json.dumps([m["features"], m["coef"], m["method_coef"], m["method_intercept"]])
    return f"3-{m['trained_through']}-{hashlib.sha256(raw.encode()).hexdigest()[:6]}"


def add_model(c, m: dict) -> str:
    i = model_id(m)
    insert(c, "models", {"id": i, "first_used": now(), "trained_through": m["trained_through"],
                         "trained_on": m["trained_on"], "weights": json.dumps(m)}, "INSERT OR IGNORE")
    return i


def add_prediction(c, row: dict) -> tuple[str, bool]:
    """Save a prediction. Asking the same thing twice returns the first row instead of a copy."""
    last = c.execute("SELECT * FROM predictions WHERE a_id = ? AND b_id = ? AND source = 'asked' AND outcome IS NULL "
                     "ORDER BY made_at DESC, rowid DESC LIMIT 1", (row["a_id"], row["b_id"])).fetchone()
    if last and all(last[k] == row.get(k) for k in ("a_win", "options", "model_id", "app", "cid", "starts", "a_odds", "b_odds")):
        return last["id"], False
    i = new_id()
    insert(c, "predictions", {"id": i, "made_at": now(), "source": "asked", **row})
    return i, True


def import_ledger(c, lines: pd.DataFrame, ids: dict) -> int:
    """Copy the public record in ledger/predictions.csv. Lines already here are skipped."""
    n, blank = 0, lambda v: None if pd.isna(v) else v
    for r in lines.itertuples():
        n += insert(c, "predictions", {
            "id": new_id(), "made_at": r.made_at, "source": "card", "app": "update", "cid": r.cid, "starts": r.starts,
            "a_id": ids.get(r.red_espn, "e" + r.red_espn), "b_id": ids.get(r.blue_espn, "e" + r.blue_espn),
            "a": r.red, "b": r.blue, "fight_date": r.date, "event": r.event, "a_win": r.v3, "market": blank(r.market),
            "a_odds": blank(r.red_odds), "b_odds": blank(r.blue_odds), "options": '{"red": "a"}'}, "INSERT OR IGNORE")
    return n


def before(made_at: str, starts: str | None, fought: pd.Timestamp) -> bool:
    """Was this made before the fight? The start time only helps if the fight stayed on that day. If not, it has to be from an earlier day."""
    if starts and espn.day(starts) == fought:
        return pd.Timestamp(made_at) < pd.Timestamp(starts)
    return _us_day(made_at) < fought


def _us_day(t: str) -> pd.Timestamp:
    return pd.Timestamp(t).tz_convert("America/New_York").tz_localize(None).normalize()


def settle(c, fights: pd.DataFrame, ids: dict = {}) -> int:
    """Fill in what happened. A prediction made after the fight is closed as 'late' and never counted.

    ids is ESPN id to fighter_id. Someone booked for their first UFC fight is saved as "e" + their ESPN id and gets a real one after it.
    """
    waiting = c.execute("SELECT p.*, m.trained_through FROM predictions p LEFT JOIN models m ON m.id = p.model_id WHERE outcome IS NULL").fetchall()
    done, days = {}, pd.Timedelta
    for f in fights.sort_values("date").itertuples():
        done.setdefault(frozenset((f.fighter_1_id, f.fighter_2_id)), []).append(f)
    n = 0
    for p in waiting:
        a, b = (ids.get(x[1:], x) if x and x[0] == "e" else x for x in (p["a_id"], p["b_id"]))
        made, day = _us_day(p["made_at"]), pd.Timestamp(p["fight_date"] or p["made_at"][:10])
        # The next meeting the model did not know about. If that was already over, the prediction is late
        known = pd.Timestamp(p["trained_through"]) if p["trained_through"] else made - days(days=2)
        near = [f for f in done.get(frozenset((a, b)), []) if known < f.date <= max(made + days(days=365), day + days(days=2))]
        if not near:
            continue
        f = near[0]
        outcome = "late" if not before(p["made_at"], p["starts"], f.date) else "a" if f.winner_id == a else "b" if f.winner_id == b else "none"
        c.execute("UPDATE predictions SET outcome = ?, method = ?, fought_on = ?, fight_id = ? WHERE id = ?",
                  (outcome, f.method, str(f.date.date()), f.fight_id, p["id"]))
        n += 1
    return n


def add_ratings(c, rows: list[tuple], day: str) -> int:
    """Save each fighter's rating and archetype for today, but only if something changed since last time."""
    last = {r["fighter_id"]: (r["rating"], r["archetype"], r["fights"]) for r in c.execute(
        "SELECT fighter_id, rating, archetype, fights, max(day) FROM ratings GROUP BY fighter_id")}
    new = [r for r in rows if last.get(r[0]) != (r[1], r[2], r[4])]
    c.executemany("INSERT OR REPLACE INTO ratings (fighter_id, rating, archetype, fit, fights, day) "
                  "VALUES (?, ?, ?, ?, ?, ?)", [(*r, day) for r in new])
    return len(new)


def sync(st, kinds: dict) -> dict:
    """Bring the database up to date with the results, card predictions, model and ratings in `st`."""
    from ..modeling import archetypes
    from . import ledger
    known = st.espn["athletes"].dropna(subset="fighter_id") if st.espn else None
    ids = dict(zip(known.espn_id, known.fighter_id)) if known is not None else {}
    rows = []
    for fid, s in st.states.items():
        if s.fights:
            k = kinds.get(fid)
            rows.append((fid, round(float(s.rating), 1), archetypes.NAMES[k[0]] if k else None, k[1] if k else None, s.fights))
    with connect() as c:
        return {"model": add_model(c, st.model), "card_predictions": import_ledger(c, ledger.read("predictions"), ids),
                "settled": settle(c, st.tables["fights"], ids), "ratings_changed": add_ratings(c, rows, now()[:10])}


def _what_if(r) -> bool:
    options = json.loads(r.options)
    asked = options.get("date")  # a card can still move by a day or two
    return bool(options.get("what_if")) or bool(asked) and abs(pd.Timestamp(asked) - pd.Timestamp(r.fought_on)) > pd.Timedelta(days=2)


def counted(c, source: str | None = None) -> pd.DataFrame:
    """One graded row per fight: the last prediction made before it. This is what the record is built on.

    A question about another day or with the corners swapped is about a fight that did not happen, so it does not count.
    """
    d = pd.read_sql("SELECT p.*, k.side, k.chance, k.stake, k.odds FROM predictions p LEFT JOIN picks k ON k.prediction_id = p.id "
                    "WHERE outcome IN ('a', 'b')" + (" AND source = ?" if source else ""), c, params=[source] if source else [])
    d = d[pd.Series([not _what_if(r) for r in d.itertuples()], index=d.index, dtype=bool)]
    return d.sort_values("made_at").drop_duplicates("fight_id", keep="last")
