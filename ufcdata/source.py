"""Download the raw CSVs (a daily mirror of ufcstats.com maintained on GitHub)."""
import os
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

from . import clean

BASE_URL = os.environ.get(
    "UFC_SOURCE_URL", "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main"
)

# Columns we rely on. If the source changes shape we want a loud failure, not bad data.
REQUIRED = {
    "ufc_event_details": {"EVENT", "URL", "DATE", "LOCATION"},
    "ufc_fight_results": {"EVENT", "BOUT", "OUTCOME", "WEIGHTCLASS", "METHOD", "ROUND", "TIME",
                          "TIME FORMAT", "REFEREE", "DETAILS", "URL"},
    "ufc_fight_stats": {"EVENT", "BOUT", "ROUND", "FIGHTER", "KD", "SIG.STR.", "TOTAL STR.", "TD",
                        "SUB.ATT", "REV.", "CTRL", "HEAD", "BODY", "LEG", "DISTANCE", "CLINCH",
                        "GROUND"},
    "ufc_fighter_details": {"FIRST", "LAST", "NICKNAME", "URL"},
    "ufc_fighter_tott": {"FIGHTER", "HEIGHT", "WEIGHT", "REACH", "STANCE", "DOB", "URL"},
}


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    # The source is full of stray and doubled whitespace, which breaks joins on names.
    return df.apply(lambda c: c.str.replace(r"\s+", " ", regex=True).str.strip())


def download(raw_dir: Path) -> None:
    """Fetch every file, and only replace the old copies once all of them check out."""
    new = raw_dir / "new"
    new.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    for name, required in REQUIRED.items():
        resp = session.get(f"{BASE_URL}/{name}.csv", timeout=60)
        resp.raise_for_status()
        path, old = new / f"{name}.csv", raw_dir / f"{name}.csv"
        path.write_bytes(resp.content)
        df = pd.read_csv(path, dtype=str)
        missing = required - set(df.columns)
        if missing or df.empty:
            raise ValueError(f"{name}.csv looks wrong (rows={len(df)}, missing columns={missing})")
        # The files only grow. A short one would retrain the model on part of the history
        had = len(pd.read_csv(old, dtype=str)) if old.exists() else 0
        if len(df) < .95 * had:
            raise ValueError(f"{name}.csv has {len(df)} rows, but the saved copy has {had}. If the source removed "
                             f"them on purpose, delete {old} and run the update again. To go on without new fights, add --no-download")
    try:  # a value it does not know would also stop the server from starting again
        clean.clean(read_raw(new))
    except Exception as e:
        raise ValueError(f"The new files have a problem, so the saved ones were kept: {e}. "
                         "To go on without new fights, run python -m ufcdata update --no-download") from e
    for name in REQUIRED:
        os.replace(new / f"{name}.csv", raw_dir / f"{name}.csv")


def read_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    return {name: _read(raw_dir / f"{name}.csv") for name in REQUIRED}
