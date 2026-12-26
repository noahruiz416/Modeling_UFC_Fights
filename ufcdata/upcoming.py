"""Announced UFC cards from ESPN's public scoreboard feed."""
import pandas as pd
import requests

from .clean import WEIGHT_LIMITS

URL = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"


def fetch(days: int = 90) -> list[dict]:
    today = pd.Timestamp.today().normalize()
    span = f"{today:%Y%m%d}-{today + pd.Timedelta(days=days):%Y%m%d}"
    resp = requests.get(URL, params={"dates": span}, timeout=30)
    resp.raise_for_status()
    cards = []
    for ev in resp.json().get("events", []):
        fights = []
        for c in ev["competitions"]:
            names = [x["athlete"]["displayName"] for x in c["competitors"]]
            wc = c.get("type", {}).get("abbreviation") or ""
            if len(names) != 2 or any("TBA" in n for n in names):
                continue
            womens, cls = wc.startswith("W "), wc.removeprefix("W ")
            fights.append({"a": names[0], "b": names[1], "womens": womens,
                           "weight_class": cls, "limit": WEIGHT_LIMITS.get(cls),
                           "rounds": c.get("format", {}).get("regulation", {}).get("periods", 3)})
        if fights and not ev["status"]["type"].get("completed"):
            # Main event is listed last. Feed times are UTC; the card's date is the US evening.
            date = (pd.Timestamp(ev["date"]) - pd.Timedelta(hours=5)).date()
            cards.append({"event": ev["name"], "date": str(date), "fights": fights[::-1]})
    return cards
