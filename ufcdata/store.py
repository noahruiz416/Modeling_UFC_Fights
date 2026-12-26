"""Build tables, save them to disk, and load them back."""
import json
import os
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path

import pandas as pd

from . import clean, features, model, redblue, source

DATA_DIR = Path(os.environ.get("UFC_DATA_DIR", "data"))
TABLES = ["events", "fighters", "fights", "rounds", "fighter_fights", "judge_scores",
          "red_blue", "model_fights"]


class Store:
    def __init__(self, tables: dict, states: dict, bios: dict, hist: dict, report: dict):
        self.tables, self.states, self.bios, self.report = tables, states, bios, report
        self.hist = hist

    @cached_property
    def model(self) -> dict:
        return model.train(self.tables["model_fights"])

    def predict(self, a: str, b: str, date: pd.Timestamp, limit: float | None = None,
                womens: bool = False, rounds: int = 3) -> dict:
        row = self.matchup(a, b, date) | {"weight_limit_lbs": limit, "is_womens": womens,
                                          "scheduled_rounds": rounds}
        df = pd.DataFrame([row]).astype({"weight_limit_lbs": float})
        return model.predict(self.model, df).iloc[0].to_dict()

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

    def matchup(self, a: str, b: str, date: pd.Timestamp) -> dict:
        """Features for a hypothetical fight; same columns as model_fights."""
        sa, sb = (self.states.get(x) or features.State() for x in (a, b))
        for fid, s in ((a, sa), (b, sb)):
            self._check_date(fid, s.last_date, date)
        return features.pair_features(
            features.snapshot(sa, self.bios[a], date), features.snapshot(sb, self.bios[b], date),
            self.bios[a].get("stance"), self.bios[b].get("stance"))


def build(data_dir: Path = DATA_DIR, download: bool = True) -> Store:
    raw_dir, out = data_dir / "raw", data_dir / "processed"
    if download:
        source.download(raw_dir)
    tables, report = clean.clean(source.read_raw(raw_dir))
    tables["model_fights"], states, bios = features.build(tables)
    tables["red_blue"], hist = redblue.build(tables)
    report["model_fights"] = len(tables["model_fights"])
    report["built_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        for ext, write in (("parquet", tables[name].to_parquet), ("csv", tables[name].to_csv)):
            tmp = out / f"{name}.{ext}.tmp"
            write(tmp, index=False)
            os.replace(tmp, out / f"{name}.{ext}")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return Store(tables, states, bios, hist, report)


def load(data_dir: Path = DATA_DIR) -> Store:
    """Rebuild from the saved raw files (a few seconds); download only if there are none."""
    return build(data_dir, download=not (data_dir / "raw" / "ufc_fighter_tott.csv").exists())
