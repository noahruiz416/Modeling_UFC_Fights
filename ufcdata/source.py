"""Download the raw CSVs (a daily mirror of ufcstats.com maintained on GitHub)."""
import os
from pathlib import Path

import pandas as pd
import requests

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
    raw_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for name, required in REQUIRED.items():
        resp = requests.get(f"{BASE_URL}/{name}.csv", timeout=60)
        resp.raise_for_status()
        tmp = raw_dir / f"{name}.csv.tmp"
        tmp.write_bytes(resp.content)
        df = pd.read_csv(tmp, dtype=str)
        missing = required - set(df.columns)
        if missing or df.empty:
            raise ValueError(f"{name}.csv looks wrong (rows={len(df)}, missing columns={missing})")
        pending.append((tmp, raw_dir / f"{name}.csv"))
    for tmp, final in pending:
        os.replace(tmp, final)


def read_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    return {name: _read(raw_dir / f"{name}.csv") for name in REQUIRED}
