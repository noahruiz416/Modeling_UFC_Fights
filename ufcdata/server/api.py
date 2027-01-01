"""The web server: the platform at /, the /v1 API and the raw data. Interactive docs at /docs."""
import hmac
import json
import os
from contextlib import asynccontextmanager
from datetime import date as Date
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .. import store
from ..collect.clean import WEIGHT_LIMITS
from ..tracking import db
from . import service
from .config import update_hours

WEB = Path(__file__).parent / "web"
OPEN = ("/", "/v1/health", "/openapi.json", "/favicon.ico")  # these work without a key
DOCS = ("/docs", "/docs/oauth2-redirect", "/redoc")  # they load scripts from a CDN, which could read a key saved by the website
LARGEST = 1_000_000  # bytes in a request. A batch of 50 fights is far smaller
# The website only runs its own script. The styles set widths inline, and the fonts come from Google
POLICY = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
          "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; form-action 'self'; "
          "base-uri 'none'; frame-ancestors 'none'")


@asynccontextmanager
async def lifespan(app: FastAPI):
    hours = update_hours(os.environ.get("UFC_UPDATE_HOURS") or "0")
    st = store.load(store.DATA_DIR)
    app.state.store, app.state.live, app.state.backtest = st, service.Live(st), service.backtest()
    app.state.update = {"state": "idle"}
    st.ratings  # slow the first time, so not on someone's first request
    db.sync(st, app.state.live.kinds)
    stop = service.schedule(app, hours) if hours > 0 else None
    yield
    if stop:
        stop.set()


app = FastAPI(title="UFC fight predictor", version="1.0.0", lifespan=lifespan,
              description="Use /v1 for predictions, saved history and picks. The rest is the raw data.")
KEY = os.environ.get("UFC_API_KEY", "")
if not KEY:  # without a key, only answer to this computer's own names, so a web page can't reach in
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


ORIGINS = [o.strip() for o in os.environ.get("UFC_CORS", "").split(",") if o.strip()]


@app.middleware("http")
async def check_key(request: Request, call_next):
    """With UFC_API_KEY set, every call needs it, as X-API-Key or as a bearer token. Without one, other websites can't change anything."""
    path, origin = request.scope["path"], request.headers.get("origin")
    if not KEY and origin and request.method not in ("GET", "HEAD", "OPTIONS") and not {origin, "*"} & set(ORIGINS) \
            and origin.split("//")[-1] != request.headers.get("host"):
        return JSONResponse({"detail": {"message": "Another website can't do this. Add it to UFC_CORS to allow it."}}, 403)
    if KEY and path in DOCS:
        return JSONResponse({"detail": {"message": "The interactive docs are off when the server has a key. See docs/api.md."}}, 404)
    if KEY and request.method != "OPTIONS" and path not in OPEN and not path.startswith("/web/"):
        sent = request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ")
        if not hmac.compare_digest(sent.encode(), KEY.encode()):
            return JSONResponse({"detail": {"message": "Missing or wrong API key."}}, 401)
    response = await call_next(request)
    if path not in DOCS:
        response.headers["Content-Security-Policy"] = POLICY
    return response


if ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"])


class SizeLimit:
    """Refuse a large request before it is in memory, also if it does not say how large it is."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers, parts = dict(scope["headers"]), []
        size = int(headers.get(b"content-length") or 0)
        while b"transfer-encoding" in headers and size <= LARGEST:  # sent in parts, so count them before anything reads them
            parts.append(await receive())
            size += len(parts[-1].get("body", b""))
            if not parts[-1].get("more_body"):
                break
        if size > LARGEST:
            return await JSONResponse({"detail": {"message": "That request is too large."}}, 413)(scope, receive, send)

        async def again():
            return parts.pop(0) if parts else await receive()
        await self.app(scope, again, send)


app.add_middleware(SizeLimit)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, e: RequestValidationError):
    """Explain the error without repeating the input, which can be very large or impossible to write as JSON."""
    return Response(json.dumps({"detail": [{k: x[k] for k in ("type", "loc", "msg")} for x in e.errors()]}), 422, media_type="application/json")


app.include_router(service.router)
app.mount("/web", StaticFiles(directory=WEB), name="web")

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


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB / "index.html")


@app.get("/status")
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
    if not service._updating.acquire(blocking=False):
        raise HTTPException(409, {"message": "An update is already running."})
    try:
        with store.only_one():
            st = store.build(store.DATA_DIR)
        fresh = service.Live(st)
        st.ratings  # as at startup, so not on someone's first request
        db.sync(st, fresh.kinds)
        request.app.state.store, request.app.state.live = st, fresh
    except Exception as e:
        raise HTTPException(502, f"Refresh failed, still serving the previous data: {e}")
    finally:
        service._updating.release()
    return request.app.state.store.report
