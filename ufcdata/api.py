"""Local REST API. Interactive docs at /docs."""
import json
import threading
from contextlib import asynccontextmanager
from datetime import date as Date
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse

from . import store
from .clean import WEIGHT_LIMITS

_refresh_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = store.load(store.DATA_DIR)
    yield


app = FastAPI(title="UFC fight data", version="0.1.0", lifespan=lifespan)

Limit = Query(50, ge=1, le=1000)
Offset = Query(0, ge=0)


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso", date_unit="s"))


def _page(df: pd.DataFrame, limit: int, offset: int) -> dict:
    return {"total": len(df), "limit": limit, "offset": offset,
            "results": _records(df.iloc[offset: offset + limit])}


def _one(df: pd.DataFrame, col: str, value: str, what: str) -> dict:
    hit = df[df[col] == value]
    if hit.empty:
        raise HTTPException(404, f"No {what} with id {value!r}")
    return _records(hit.head(1))[0]


def _find_fighter(st, ref: str) -> str:
    """Accept an id or an exact (case-insensitive) name."""
    if ref in st.bios:
        return ref
    f = st.tables["fighters"]
    hits = f[f["name"].str.lower() == ref.strip().lower()]
    if hits.empty:
        raise HTTPException(404, f"No fighter {ref!r}. Try /fighters?q=")
    if len(hits) > 1:
        raise HTTPException(409, {"message": f"Several fighters are named {ref!r}; use an id",
                                  "candidates": _records(hits)})
    return hits.iloc[0]["fighter_id"]


@app.get("/")
def summary(request: Request):
    """Row counts, date range, and what the cleaner dropped or guessed."""
    return request.app.state.store.report


@app.get("/events")
def events(request: Request, q: str | None = None, date_from: Date | None = None,
           date_to: Date | None = None, limit: int = Limit, offset: int = Offset):
    df = request.app.state.store.tables["events"]
    if q:
        df = df[df["event"].str.contains(q, case=False, regex=False)]
    if date_from:
        df = df[df["date"] >= pd.Timestamp(date_from)]
    if date_to:
        df = df[df["date"] <= pd.Timestamp(date_to)]
    return _page(df.sort_values("date", ascending=False), limit, offset)


@app.get("/events/{event_id}")
def event(request: Request, event_id: str):
    t = request.app.state.store.tables
    out = _one(t["events"], "event_id", event_id, "event")
    out["fights"] = _records(t["fights"][t["fights"]["event_id"] == event_id])
    return out


@app.get("/fights")
def fights(request: Request, fighter: str | None = Query(None, description="Id or exact name"),
           weight_class: str | None = None, womens: bool | None = None,
           title_fight: bool | None = None,
           method: Literal["KO/TKO", "Submission", "Decision", "DQ", "Other"] | None = None,
           date_from: Date | None = None, date_to: Date | None = None,
           limit: int = Limit, offset: int = Offset):
    st = request.app.state.store
    df = st.tables["fights"]
    if fighter:
        fid = _find_fighter(st, fighter)
        df = df[(df["fighter_1_id"] == fid) | (df["fighter_2_id"] == fid)]
    if weight_class:
        df = df[df["weight_class"].str.lower() == weight_class.lower()]
    if womens is not None:
        df = df[df["is_womens"] == womens]
    if title_fight is not None:
        df = df[df["is_title_fight"] == title_fight]
    if method:
        df = df[df["method"] == method]
    if date_from:
        df = df[df["date"] >= pd.Timestamp(date_from)]
    if date_to:
        df = df[df["date"] <= pd.Timestamp(date_to)]
    return _page(df, limit, offset)


@app.get("/fights/{fight_id}")
def fight(request: Request, fight_id: str):
    """One fight with round-by-round stats and judge scores."""
    t = request.app.state.store.tables
    out = _one(t["fights"], "fight_id", fight_id, "fight")
    out["rounds"] = _records(t["rounds"][t["rounds"]["fight_id"] == fight_id])
    out["judge_scores"] = _records(t["judge_scores"][t["judge_scores"]["fight_id"] == fight_id])
    return out


@app.get("/fighters")
def fighters(request: Request, q: str | None = Query(None, description="Part of a name"),
             limit: int = Limit, offset: int = Offset):
    df = request.app.state.store.tables["fighters"]
    if q:
        df = df[df["name"].str.contains(q, case=False, regex=False)
                | df["nickname"].str.contains(q, case=False, regex=False).fillna(False).astype(bool)]
    return _page(df, limit, offset)


@app.get("/fighters/{fighter}")
def fighter(request: Request, fighter: str):
    """Profile plus full UFC history with per-fight totals. Accepts an id or exact name."""
    t = request.app.state.store.tables
    fid = _find_fighter(request.app.state.store, fighter)
    out = _one(t["fighters"], "fighter_id", fid, "fighter")
    ff = t["fighter_fights"]
    out["fights"] = _records(ff[ff["fighter_id"] == fid].sort_values("date", ascending=False))
    return out


@app.get("/matchup")
def matchup(request: Request, a: str, b: str,
            date: Date | None = Query(None, description="Fight date; defaults to today")):
    """Model-ready features for an upcoming or hypothetical fight."""
    st = request.app.state.store
    ia, ib = _find_fighter(st, a), _find_fighter(st, b)
    if ia == ib:
        raise HTTPException(422, "a and b are the same fighter")
    when = pd.Timestamp(date or Date.today())
    try:
        feats = st.matchup(ia, ib, when)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"a_id": ia, "a_name": st.bios[ia]["name"], "b_id": ib, "b_name": st.bios[ib]["name"],
            "date": str(when.date()), "features": _records(pd.DataFrame([feats]))[0]}


@app.get("/predict")
def predict(request: Request, a: str, b: str,
            weight_class: Literal["Strawweight", "Flyweight", "Bantamweight", "Featherweight",
                                  "Lightweight", "Welterweight", "Middleweight",
                                  "Light Heavyweight", "Heavyweight"] | None = None,
            womens: bool = False, rounds: int = Query(3, ge=1, le=5),
            red: Literal["a", "b"] | None = Query(None, description="Who has the red corner, if known"),
            date: Date | None = Query(None, description="Fight date; defaults to today")):
    """Chance of each fighter winning and of each method. The why_ values are log-odds for a."""
    st = request.app.state.store
    ia, ib = _find_fighter(st, a), _find_fighter(st, b)
    if ia == ib:
        raise HTTPException(422, "a and b are the same fighter")
    try:
        p = st.predict(ia, ib, pd.Timestamp(date or Date.today()),
                       WEIGHT_LIMITS.get(weight_class), womens, rounds, red)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"a": st.bios[ia]["name"], "b": st.bios[ib]["name"],
            **{k: round(v, 4) for k, v in p.items()}}


@app.get("/matchup/red_blue")
def matchup_red_blue(
        request: Request, red: str, blue: str,
        weight_class: Literal["Strawweight", "Flyweight", "Bantamweight", "Featherweight",
                              "Lightweight", "Welterweight", "Middleweight", "Light Heavyweight",
                              "Heavyweight", "Catch Weight"],
        womens: bool = False, title_bout: bool = False, referee: str | None = None,
        location: str | None = None,
        date: Date | None = Query(None, description="Fight date; defaults to today")):
    """An upcoming fight as one row in the R_/B_ layout, ready for a model trained on red_blue."""
    st = request.app.state.store
    r, b = _find_fighter(st, red), _find_fighter(st, blue)
    if r == b:
        raise HTTPException(422, "red and blue are the same fighter")
    try:
        row = st.red_blue_row(r, b, pd.Timestamp(date or Date.today()), weight_class, womens,
                              title_bout, referee, location)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return _records(pd.DataFrame([row]).drop(columns="Winner"))[0]


@app.get("/datasets/{name}")
def dataset(name: Literal["events", "fighters", "fights", "rounds", "fighter_fights",
                          "judge_scores", "red_blue", "model_fights"],
            format: Literal["csv", "parquet"] = "csv"):
    """Download a whole table."""
    return FileResponse(store.DATA_DIR / "processed" / f"{name}.{format}",
                        filename=f"{name}.{format}")


@app.post("/refresh")
def refresh(request: Request):
    """Pull the latest source files and rebuild. On failure the current data stays live."""
    if not _refresh_lock.acquire(blocking=False):
        raise HTTPException(409, "A refresh is already running")
    try:
        request.app.state.store = store.build(store.DATA_DIR)
    except Exception as e:
        raise HTTPException(502, f"Refresh failed, still serving the previous data: {e}")
    finally:
        _refresh_lock.release()
    return request.app.state.store.report
