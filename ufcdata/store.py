"""Build tables, save them to disk, and load them back."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path

import pandas as pd

from .collect import clean, espn, source
from .modeling import features, model, ratings, redblue

DATA_DIR = Path(os.environ.get("UFC_DATA_DIR", "data"))
TABLES = ["events", "fighters", "fights", "rounds", "fighter_fights", "judge_scores",
          "red_blue", "model_fights"]


@contextmanager
def only_one(wait: float = 0):
    """One program at a time may rebuild the data or add to the ledger. SQLite lets go of the lock after a crash."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DATA_DIR / "update.lock", timeout=wait, isolation_level=None)
    try:
        try:
            c.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            raise RuntimeError("Another update is running. Try again when it is done.") from None
        yield
    finally:
        c.close()


class Store:
    def __init__(self, tables: dict, states: dict, bios: dict, hist: dict, report: dict,
                 espn_tables: dict):
        self.tables, self.states, self.bios, self.report = tables, states, bios, report
        self.hist, self.espn = hist, espn_tables

    @cached_property
    def model(self) -> dict:
        return model.train(self.tables["model_fights"])

    @cached_property
    def ratings(self) -> ratings.Current:
        return ratings.Current(self.tables, self.espn, pd.Timestamp.today().normalize(), self.tables.get("form"))

    def predict_row(self, a: str, b: str, date: pd.Timestamp, limit: float | None = None,
                    womens: bool = False, rounds: int = 3, red: str | None = None,
                    top_two: bool = False) -> pd.DataFrame:
        """red: which of the two has the red corner, 'a' or 'b'. Leave it out if you don't know."""
        row = self.matchup(a, b, date) | {"weight_limit_lbs": limit, "is_womens": womens,
                                          "scheduled_rounds": rounds}
        df = pd.DataFrame([row]).astype({"weight_limit_lbs": float})
        debut = row["a_ufc_fights"] == 0 or row["b_ufc_fights"] == 0
        return df.join(ratings.corner([{"a": 1, "b": -1}.get(red, 0)], debut, top_two, df.index))

    def predict(self, *args, **kwargs) -> dict:
        return model.predict(self.model, self.predict_row(*args, **kwargs)).iloc[0].to_dict()

    def _check_date(self, fid: str, last, date: pd.Timestamp) -> None:
        if last is not None and date <= last:
            raise ValueError(f"date must be after {self.bios[fid]['name']}'s last fight "
                             f"({last.date()}); for past fights use the red_blue or "
                             "model_fights tables")

    def red_blue_row(self, red: str, blue: str, date: pd.Timestamp, weight_class: str,
                     womens: bool, title_bout: bool, referee: str | None,
                     location: str | None) -> dict:
        """One upcoming fight as a row of the red_blue table."""
        sides = []
        for fid in (red, blue):
            h = self.hist.get(fid) or redblue.History()
            self._check_date(fid, h.last_date, date)
            sides.append(redblue._side(h, self.bios[fid], date))
        return redblue.make_row(
            *sides, R_fighter=self.bios[red]["name"], B_fighter=self.bios[blue]["name"],
            Referee=referee, date=date, location=location, title_bout=title_bout,
            weight_class=redblue.weight_label(weight_class, womens))

    def matchup(self, a: str, b: str, date) -> dict:
        """Features for a hypothetical fight; same columns as model_fights. date can be a pair, one day per fighter."""
        da, db = date if isinstance(date, tuple) else (date, date)
        sa, sb = (self.states.get(x) or features.State() for x in (a, b))
        for fid, s, d in ((a, sa, da), (b, sb, db)):
            self._check_date(fid, s.last_date, d)
        row = features.pair_features(
            features.snapshot(sa, self.bios[a], da), features.snapshot(sb, self.bios[b], db),
            self.bios[a].get("stance"), self.bios[b].get("stance"))
        both = [self.ratings.of(x, s.fights, d) for x, s, d in ((a, sa, da), (b, sb, db))]
        return row | ratings.pair(*both, [0]).iloc[0].to_dict()


def build(data_dir: Path = DATA_DIR, download: bool = True, rate: bool = True,
          refresh_ratings: bool | None = None) -> Store:
    """Ratings take about a minute, so they are reused unless there is new data. rate=False skips them."""
    refresh_ratings = download if refresh_ratings is None else refresh_ratings
    raw_dir, out = data_dir / "raw", data_dir / "processed"
    if download:
        source.download(raw_dir)
    tables, report = clean.clean(source.read_raw(raw_dir))
    tables["model_fights"], states, bios = features.build(tables)
    tables["red_blue"], hist = redblue.build(tables)
    if not rate:
        return Store(tables, states, bios, hist, report, None)
    extra = espn.load(data_dir / "espn")
    m, saved = tables["model_fights"], out / "ratings.parquet"
    rated = pd.read_parquet(saved) if saved.exists() and not refresh_ratings else None
    if rated is None or not {f"a_{c}" for c in ratings.COLUMNS} <= set(rated) or set(rated.fight_id) != set(m.fight_id[m.date >= ratings.SINCE]):
        rated = ratings.build(m, tables, extra)
        refresh_ratings = True
    tables["ratings"] = rated
    tables["model_fights"] = espn.add_market(m.merge(rated, on="fight_id", how="left"), extra)
    kept = out / "form.parquet"  # ratings of fighters who have been away for years
    if refresh_ratings or not kept.exists():
        out.mkdir(parents=True, exist_ok=True)
        ratings.form(tables, extra, pd.Timestamp.today().normalize()).to_parquet(kept)
    tables["form"] = pd.read_parquet(kept)
    report["model_fights"] = len(tables["model_fights"])
    report["built_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out.mkdir(parents=True, exist_ok=True)
    for name in [*TABLES, "ratings"]:
        for ext, write in (("parquet", tables[name].to_parquet), ("csv", tables[name].to_csv)):
            tmp = out / f"{name}.{ext}.tmp"
            write(tmp, index=False)
            os.replace(tmp, out / f"{name}.{ext}")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return Store(tables, states, bios, hist, report, extra)


@only_one(wait=900)  # an update takes a few minutes
def load(data_dir: Path = DATA_DIR) -> Store:
    """Rebuild from the saved raw files (a few seconds); download only if there are none."""
    return build(data_dir, download=not all((data_dir / "raw" / f"{n}.csv").exists() for n in source.REQUIRED))
