"""The /v1 API: predictions you can call from any program, saved in the database as they are made."""
import json
import threading
import time
from datetime import date as Date
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import archetypes, db, espn, model, ratings, store
from .clean import WEIGHT_LIMITS
from .export import APP_DIR

router = APIRouter(prefix="/v1", tags=["Platform"])
RETIRED = ratings.AWAY  # after this long away, a fighter is judged as they were after their last fight
CLASSES = {v: k for k, v in WEIGHT_LIMITS.items()}
WeightClass = Literal["Strawweight", "Flyweight", "Bantamweight", "Featherweight", "Lightweight", "Welterweight",
                      "Middleweight", "Light Heavyweight", "Heavyweight"]
_updating = threading.Lock()


class Live:
    """The loaded data plus what gets looked up on every request. A new one replaces the old one after an update."""

    def __init__(self, st: store.Store):
        self.st, self.model_id = st, db.model_id(st.model)
        self.kinds = archetypes.describe(st.tables["fighter_fights"])
        self.cards = self._cards()
        self.by_cid = {f["cid"]: (c, f) for c in self.cards for f in c["fights"]}
        self.booked = {f[f"{s}_id"] for _, f in self.by_cid.values() for s in "ab"}  # not retired, however long they have been away
        self.by_pair = {frozenset((f["a_id"], f["b_id"])): f["cid"] for c in self.cards for f in c["fights"]}
        for _, f in self.by_cid.values():  # fighters who have not had a UFC fight yet
            for s in "ab":
                st.bios.setdefault(f[f"{s}_id"], {"name": f[s]})
        fought = st.tables["fights"].sort_values("date")
        self.limit, self.womens = {}, {}
        for r in fought.itertuples():
            for i in (r.fighter_1_id, r.fighter_2_id):
                self.womens[i] = bool(r.is_womens)
                if pd.notna(r.weight_limit_lbs):
                    self.limit[i] = float(r.weight_limit_lbs)
        for _, f in self.by_cid.values():
            for s in "ab":
                self.womens.setdefault(f[f"{s}_id"], f["womens"])
                if f["limit"]:
                    self.limit.setdefault(f[f"{s}_id"], float(f["limit"]))
        known = st.espn["athletes"].dropna(subset="fighter_id") if st.espn else None
        self.was = {f: "e" + e for e, f in zip(known.espn_id, known.fighter_id)} if known is not None else {}  # their id before a first UFC fight
        self.index = []
        for i in self.womens:
            name, nick = st.bios[i]["name"], st.bios[i].get("nickname")
            nick = nick if isinstance(nick, str) else None
            s = st.states.get(i)
            self.index.append({"id": i, "name": name, "nickname": nick, "record": self.record(i),
                               "weight_class": CLASSES.get(self.limit.get(i)), "womens": self.womens[i],
                               "last_fight": _day(s and s.last_date), "archetype": self.kind(i), "_key": espn.norm(f"{name} {nick or ''}"),
                               "_name": espn.norm(name)})
        self.index.sort(key=lambda r: r["last_fight"] or "9999", reverse=True)
        self.names = {}
        for r in self.index:
            self.names.setdefault(r["_name"], []).append(r["id"])

    def _cards(self) -> list[dict]:
        p = APP_DIR / "cards.json"
        cards = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        return [c for c in cards if _ahead(c)]

    def record(self, i: str) -> str:
        s = self.st.states.get(i)
        if not s or not s.fights:
            return "0-0"
        rest = s.fights - s.wins - s.losses
        return f"{s.wins}-{s.losses}" + (f"-{rest}" if rest else "")

    def kind(self, i: str) -> str | None:
        return archetypes.NAMES[self.kinds[i][0]] if i in self.kinds else None

    def find(self, ref: str) -> str:
        """An id or a full name. Accents, capitals and punctuation do not matter."""
        if ref in self.womens:
            return ref
        hits = self.names.get(espn.norm(ref), [])
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise HTTPException(409, {"message": f"Several fighters are named {ref!r}. Use an id.",
                                      "candidates": [_public(r) for r in self.index if r["id"] in hits]})
        close = self.search(ref, 5) if ref.strip() else []
        raise HTTPException(404, {"message": f"No fighter named {ref!r}.", "did_you_mean": [r["name"] for r in close]})

    def search(self, q: str, limit: int) -> list[dict]:
        words = [w for w in (espn.norm(w) for w in q.split()) if w]
        hits = [r for r in self.index if all(w in r["_key"] for w in words)] if words else self.index if not q.strip() else []
        key = espn.norm(q)
        return sorted(hits, key=lambda r: not r["_name"].startswith(key))[:limit]


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    a: str | None = Field(None, max_length=100, description="First fighter: full name or id")
    b: str | None = Field(None, max_length=100, description="Second fighter")
    cid: str | None = Field(None, max_length=40, description="Or a fight from /v1/cards. This fills in everything else")
    red: Literal["a", "b"] | None = Field(None, description="Who has the red corner, if known")
    rounds: Literal[3, 5] = 3
    weight_class: WeightClass | None = Field(None, description="Defaults to the heavier of the two fighters' usual classes")
    date: Date | None = Field(None, description="Fight date. Defaults to today")
    app: str | None = Field(None, max_length=60, description="A name for the program that is asking")
    save: bool = Field(True, description="Keep this prediction in the database")

    @model_validator(mode="after")
    def who(self):
        if not self.cid and not (self.a and self.b):
            raise ValueError("Send a and b, or a cid")
        return self


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fights: list[Ask] = Field(min_length=1, max_length=50)


class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prediction_id: str
    side: Literal["a", "b"]
    chance: float | None = Field(None, gt=0, lt=1, description="Your own chance for that side")
    stake: float | None = Field(None, gt=0, le=1e6, description="Paper bet")
    odds: float | None = Field(None, gt=1, le=1000, description="Decimal odds, so 2.5 returns 2.5 times the stake")
    note: str | None = Field(None, max_length=500)

    @model_validator(mode="after")
    def bet(self):
        if self.stake and not self.odds:
            raise ValueError("A bet needs odds")
        return self


def _today() -> pd.Timestamp:
    return pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()


def _ahead(card: dict) -> bool:
    return card["date"] >= str(_today().date())


def _day(d) -> str | None:
    return None if d is None or pd.isna(d) else str(pd.Timestamp(d).date())


def _public(r: dict) -> dict:
    return {k: v for k, v in r.items() if k[0] != "_"}


def live(request: Request) -> Live:
    return request.app.state.live


def _fighter(L: Live, i: str) -> dict:
    out = {"id": i, "name": L.st.bios[i]["name"], "record": L.record(i), "archetype": None}
    if i in L.kinds:
        k = L.kinds[i]
        out["archetype"] = {"name": archetypes.NAMES[k[0]], "fit": k[1],
                            "also": None if k[2] is None else {"name": archetypes.NAMES[k[2]], "fit": k[3]},
                            "more_than_most": [{"habit": archetypes.RATES[j], "above_percent": p} for j, p in k[4] if p >= 60],
                            "most_similar": k[5]}
    return out


def answer(L: Live, q: Ask) -> tuple[dict, dict]:
    """The reply, and the row to save."""
    st, card, top = L.st, None, False
    if q.cid:
        if q.cid not in L.by_cid or not _ahead(L.by_cid[q.cid][0]):
            raise HTTPException(404, {"message": f"No upcoming fight with cid {q.cid!r}. See /v1/cards."})
        card, f = L.by_cid[q.cid]
        a, b, red, rounds, limit, womens, top = f["a_id"], f["b_id"], "a", f["rounds"], f["limit"], f["womens"], f["top"]
        when = days = pd.Timestamp(card["date"])
    else:
        a, b, red, rounds, f = L.find(q.a), L.find(q.b), q.red, q.rounds, None
        if not q.date and (c := L.by_pair.get(frozenset((a, b)))) and _ahead(L.by_cid[c][0]):
            card, f = L.by_cid[c]  # a real booking, so it fills in what was not sent
            red, top = red or ("a" if f["a_id"] == a else "b"), f["top"]
            rounds = q.rounds if "rounds" in q.model_fields_set else f["rounds"]
        womens = L.womens[a]
        limits = [x for x in (L.limit.get(a), L.limit.get(b)) if x]
        limit = WEIGHT_LIMITS[q.weight_class] if q.weight_class else f["limit"] if f and f["limit"] else max(limits) if limits else None
        when = days = pd.Timestamp(q.date) if q.date else pd.Timestamp(card["date"]) if card else _today()
        if not q.date and not card:
            last = [st.states[i].last_date if i in st.states else None for i in (a, b)]
            days = tuple(when if d is None or i in L.booked or when - d <= RETIRED else d + ratings.AFTER for i, d in zip((a, b), last))
            # Fought today or yesterday: ask about the first day a new fight is possible
            days = tuple(max(x, d + pd.Timedelta(days=1)) if d is not None else x for x, d in zip(days, last))
    if a == b:
        raise HTTPException(422, {"message": "Pick two different fighters."})
    if L.womens[a] != L.womens[b]:
        raise HTTPException(422, {"message": "The model has only seen men fight men and women fight women."})
    try:
        p = st.predict(a, b, days, limit, womens, rounds, red, top)
    except ValueError as e:
        raise HTTPException(422, {"message": str(e)})
    names, w = {"a": st.bios[a]["name"], "b": st.bios[b]["name"]}, p["a_win"]
    points = {g[4:]: 100 * w * (1 - w) * v for g, v in p.items() if g.startswith("why_")}
    fights = {s: st.states[i].fights if i in st.states else 0 for s, i in (("a", a), ("b", b))}
    notes = [f"{names[s]} has {'only ' + str(n) if n else 'no'} UFC fight{'' if n == 1 else 's'}, so this is less certain."
             for s, n in fights.items() if n < 3]
    if isinstance(days, tuple):
        notes += [f"{names[s]} has not fought in the UFC since {st.states[i].last_date.year}, so this is based on their form after that fight."
                  for s, i in (("a", a), ("b", b)) if i in st.states and i not in L.booked and st.states[i].last_date and when - st.states[i].last_date > RETIRED]
    reply = {
        "a": _fighter(L, a), "b": _fighter(L, b), "a_win": round(w, 4), "b_win": round(1 - w, 4),
        "favorite": "a" if w >= .5 else "b",
        "how": {s: {m: round(p[f"{s}_{m}"], 4) for m in model.METHODS} for s in "ab"},
        "goes_to_decision": round(p["distance"], 4),
        "reasons": [{"area": g, "points": round(abs(v), 1), "toward": "a" if v > 0 else "b"}
                    for g, v in sorted(points.items(), key=lambda x: -abs(x[1])) if abs(v) >= .05],
        "notes": notes, "red": red, "rounds": rounds, "weight_class": CLASSES.get(limit), "womens": womens,
        "date": _day(when), "event": None, "model": L.model_id}
    cid = q.cid
    if not cid and (c := L.by_pair.get(frozenset((a, b)))) and _ahead(L.by_cid[c][0]):
        cid, card = c, L.by_cid[c][0]  # asked by name, but it is a real booking
    reply["event"] = card and card["event"]
    row = {"app": q.app, "cid": cid, "starts": card and card["start"], "a_id": a, "b_id": b, "a": names["a"], "b": names["b"],
           "fight_date": card["date"] if card else _day(q.date), "event": card and card["event"], "a_win": reply["a_win"],
           "options": json.dumps({"red": red, "rounds": rounds, "limit": limit, "date": _day(q.date)}, sort_keys=True), "model_id": L.model_id}
    if card and (o := L.by_cid[cid][1].get("odds")):
        same = L.by_cid[cid][1]["a_id"] == a
        row |= {"market": o["p"] if same else round(1 - o["p"], 4), "a_odds": o["a" if same else "b"], "b_odds": o["b" if same else "a"]}
        reply["odds"] = {"a_win": row["market"], "a": row["a_odds"], "b": row["b_odds"], "book": o["book"]}
    return reply, row | {"answer": json.dumps(reply)}


@router.get("/health", tags=["Status"])
def health(request: Request):
    """Whether the server is running, which model it uses and how recent the data is."""
    s, L = request.app.state, live(request)
    return {"ok": True, "model": L.model_id, "results_through": L.st.model["trained_through"], "trained_on": L.st.model["trained_on"],
            "fighters": len(L.index), "upcoming_fights": len(L.by_cid), "update": s.update}


@router.get("/fighters")
def fighters(request: Request, q: str = Query("", max_length=100, description="Part of a name or nickname"),
             limit: int = Query(10, ge=1, le=100)):
    """Search for a fighter. The most recently active fighters are listed first."""
    return [_public(r) for r in live(request).search(q, limit)]


@router.get("/fighters/{fighter}")
def profile(request: Request, fighter: str):
    """The style, results and rating of one fighter after every UFC fight."""
    L = live(request)
    i = L.find(fighter)
    s, bio, t = L.st.states.get(i), L.st.bios[i], L.st.tables
    text = lambda k: bio.get(k) if isinstance(bio.get(k), str) else None
    num = lambda v: None if v is None or pd.isna(v) else float(v)
    ff = t["fighter_fights"]
    ff = ff[ff.fighter_id == i].sort_values("date")
    m = t["model_fights"]
    before = {r.fight_id: r.a_rating if r.a_id == i else r.b_rating for r in m[(m.a_id == i) | (m.b_id == i)][["fight_id", "a_id", "a_rating", "b_rating"]].itertuples()}
    rows = list(ff.itertuples())
    past = [{"fight_id": r.fight_id, "date": _day(r.date), "event": r.event, "opponent": r.opponent, "opponent_id": r.opponent_id, "result": r.result,
             "method": r.method, "round": num(r.round), "rating_before": num(before.get(r.fight_id))} for r in rows]
    for x, y in zip(past, past[1:]):
        x["rating_after"] = y["rating_before"]
    if past:
        past[-1]["rating_after"] = round(float(s.rating), 1)
    born = pd.Timestamp(bio["dob"]) if bio.get("dob") is not None and pd.notna(bio.get("dob")) else None
    with db.connect() as c:
        saved = [dict(r) for r in c.execute("SELECT day, rating, archetype, fit FROM ratings WHERE fighter_id = ? ORDER BY day", (i,))]
        asked = [_row(r) for r in c.execute(f"{SELECT} WHERE a_id IN (?, ?) OR b_id IN (?, ?) ORDER BY made_at DESC LIMIT 20", (i, L.was.get(i)) * 2)]
    return _fighter(L, i) | {
        "nickname": text("nickname"), "stance": text("stance"), "born": _day(born), "height_in": num(bio.get("height_in")),
        "reach_in": num(bio.get("reach_in")), "weight_class": CLASSES.get(L.limit.get(i)), "womens": L.womens[i],
        "rating": round(float(s.rating), 1) if s else None, "fights": past[::-1], "saved_ratings": saved, "predictions": asked}


@router.get("/cards")
def cards(request: Request):
    """Upcoming cards with the current prediction for every fight. a has the red corner."""
    return [c for c in live(request).cards if _ahead(c)]


SELECT = ("SELECT p.*, k.id AS pick_id, k.side, k.chance, k.stake, k.odds, k.note, k.made_at AS picked_at "
          "FROM predictions p LEFT JOIN picks k ON k.prediction_id = p.id")
PICK = ("pick_id", "side", "chance", "stake", "odds", "note", "picked_at")


def _row(r) -> dict:
    d = dict(r)
    pick = {k.removesuffix("_id") if k == "pick_id" else k: d.pop(k) for k in PICK}
    d["b_win"], d["options"] = round(1 - d["a_win"], 4), json.loads(d["options"])
    d.pop("answer")
    d["correct"] = None if d["outcome"] not in db.GRADED else (d["a_win"] >= .5) == (d["outcome"] == "a")
    old = d["fight_date"] and pd.Timestamp(d["fight_date"]) < _today() - pd.Timedelta(days=10)
    d["status"] = {"late": "not counted", "none": "no winner"}.get(d["outcome"], "graded") if d["outcome"] else "no result" if old else "waiting"
    d["pick"] = None
    if pick["pick"]:
        # A pick on a fight without a start time can't be locked, so one made too late is left out here instead
        ok = d["outcome"] and d["outcome"] != "late" and db.before(pick["picked_at"], d["starts"], pd.Timestamp(d["fought_on"]))
        won = None if d["outcome"] not in db.GRADED or not ok else pick["side"] == d["outcome"]
        profit = None if not pick["stake"] or not ok else 0 if won is None else round(
            pick["stake"] * (pick["odds"] - 1) if won else -pick["stake"], 2)
        d["pick"] = {**pick, "id": pick["pick"], "correct": won, "profit": profit}
        del d["pick"]["pick"]
    return d


@router.post("/predictions")
def predict(request: Request, ask: Ask):
    """Predict the winner, the ways the fight could end and the reasons. The prediction is saved unless "save" is false."""
    reply, row = answer(live(request), ask)
    if ask.save:
        with db.connect() as c:
            reply["id"], reply["new"] = db.add_prediction(c, row)
    return reply


@router.post("/predictions/batch")
def predict_many(request: Request, batch: Batch):
    """Make up to 50 predictions at once. If one fails, none are saved."""
    out = []
    for i, ask in enumerate(batch.fights):
        try:
            out.append((ask, *answer(live(request), ask)))
        except HTTPException as e:
            raise HTTPException(e.status_code, {"fight": i, **e.detail})
    with db.connect() as c:
        for ask, reply, row in out:
            if ask.save:
                reply["id"], reply["new"] = db.add_prediction(c, row)
    return [reply for _, reply, _ in out]


@router.get("/predictions")
def history(status: Literal["waiting", "graded"] | None = None, source: Literal["asked", "card"] | None = None,
            q: str = Query("", max_length=100, description="Fighter, event or app"), picks: bool = False,
            limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0, le=10**9)):
    """All saved predictions, newest first."""
    where, args = ["1"], []
    if status:
        where.append("outcome IS NULL" if status == "waiting" else "outcome IN ('a', 'b')")
    if source:
        where.append("source = ?")
        args.append(source)
    if q.strip():
        where.append("instr(lower(a || ' ' || b || ' ' || coalesce(event, '') || ' ' || coalesce(app, '')), lower(?)) > 0")
        args.append(q.strip())
    if picks:
        where.append("k.id IS NOT NULL")
    w = " WHERE " + " AND ".join(where)
    with db.connect() as c:
        n = c.execute(f"SELECT count(*) FROM predictions p LEFT JOIN picks k ON k.prediction_id = p.id{w}", args).fetchone()[0]
        rows = c.execute(f"{SELECT}{w} ORDER BY p.made_at DESC, p.rowid DESC LIMIT ? OFFSET ?", (*args, limit, offset)).fetchall()
    return {"total": n, "results": [_row(r) for r in rows]}


def _get(c, i: str):
    r = c.execute(f"{SELECT} WHERE p.id = ?", (i,)).fetchone()
    if not r:
        raise HTTPException(404, {"message": f"No saved prediction {i!r}."})
    return r


@router.get("/predictions/{prediction_id}")
def one(prediction_id: str):
    """One saved prediction with its full original answer."""
    with db.connect() as c:
        r = _get(c, prediction_id)
    return _row(r) | {"answer": json.loads(r["answer"]) if r["answer"] else None}


def _started(c, r) -> pd.Timestamp | None:
    """When the fight started, if it has. The newest line for these two on a card knows if it was moved or booked later."""
    card = c.execute("SELECT starts FROM predictions WHERE source = 'card' AND (a_id, b_id) IN (VALUES (?, ?), (?, ?)) AND starts > ? "
                     "ORDER BY made_at DESC, rowid DESC LIMIT 1", (r["a_id"], r["b_id"], r["b_id"], r["a_id"], r["made_at"])).fetchone()
    starts = card["starts"] if card else r["starts"]
    return pd.Timestamp(starts) if starts and pd.Timestamp(starts) <= pd.Timestamp.now(tz="UTC") else None


@router.delete("/predictions/{prediction_id}", status_code=204)
def forget(request: Request, prediction_id: str):
    """Delete a prediction that was asked for. Card predictions and any fight that has started are kept, so that the record stays complete."""
    with db.connect() as c:
        r = _get(c, prediction_id)
        if r["source"] == "card" or r["outcome"]:
            raise HTTPException(409, {"message": "This one is part of the record, so it can't be deleted."})
        started = _started(c, r)
        if started and str(espn.day(started).date()) > live(request).st.model["trained_through"]:  # otherwise it was called off
            raise HTTPException(409, {"message": "That fight has started, so this can't be deleted."})
        c.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))


def _open(c, r) -> None:
    if r["outcome"] or _started(c, r):
        raise HTTPException(409, {"message": "That fight has started, so picks are locked."})


@router.post("/picks")
def pick(p: Pick):
    """Save your own pick for a saved prediction. Sending it again replaces the earlier pick, until the card starts."""
    with db.connect() as c:
        _open(c, _get(c, p.prediction_id))
        row = p.model_dump()
        c.execute("DELETE FROM picks WHERE prediction_id = ?", (p.prediction_id,))
        db.insert(c, "picks", {"id": db.new_id(), "made_at": db.now(), **row})
        return _row(_get(c, p.prediction_id))


@router.delete("/picks/{prediction_id}", status_code=204)
def unpick(prediction_id: str):
    with db.connect() as c:
        _open(c, _get(c, prediction_id))
        c.execute("DELETE FROM picks WHERE prediction_id = ?", (prediction_id,))


def _score(p: pd.Series, a_won: pd.Series) -> dict:
    if not len(p):
        return {"fights": 0, "right": 0, "accuracy": None, "log_loss": None}
    said = np.where(a_won, p, 1 - p).astype(float).clip(1e-9)
    right = (p >= .5) == a_won
    return {"fights": len(p), "right": int(right.sum()), "accuracy": round(float(right.mean()), 4), "log_loss": round(float(-np.log(said).mean()), 4)}


@router.get("/record")
def record(request: Request):
    """The accuracy of the saved predictions. Each fight counts once, using the last prediction made before it."""
    with db.connect() as c:
        d = db.counted(c)
        sources = {k: db.counted(c, k) for k in ("card", "asked")}
        picks = [_row(r) for r in c.execute(f"{SELECT} WHERE k.id IS NOT NULL ORDER BY k.made_at DESC, k.rowid DESC")]
        waiting = c.execute("SELECT count(*) FROM predictions WHERE outcome IS NULL").fetchone()[0]
        total = c.execute("SELECT count(*) FROM predictions").fetchone()[0]
        models = [dict(r) for r in c.execute("SELECT m.id, m.first_used, m.trained_through, m.trained_on, count(p.id) AS predictions "
                                             "FROM models m LEFT JOIN predictions p ON p.model_id = m.id GROUP BY m.id ORDER BY m.first_used DESC LIMIT 20")]
    priced = d[d.market.notna()]
    done = list({p["fight_id"]: p for p in reversed(picks) if p["pick"]["correct"] is not None}.values())  # the last pick on each fight
    bets = [p["pick"] for p in picks if p["pick"]["profit"] is not None]
    return {"saved": total, "waiting": waiting,
            "all": _score(d.a_win, d.outcome == "a"), **{k: _score(v.a_win, v.outcome == "a") for k, v in sources.items()},
            "against_odds": {"model": _score(priced.a_win, priced.outcome == "a"), "odds": _score(priced.market, priced.outcome == "a")},
            "picks": {"made": len(picks), "graded": len(done), "right": sum(p["pick"]["correct"] for p in done),
                      "model_right": sum(p["correct"] for p in done), "bets": len(bets),
                      "staked": round(sum(b["stake"] for b in bets), 2), "profit": round(sum(b["profit"] for b in bets), 2)},
            "models": models, "backtest": request.app.state.backtest}


def backtest() -> dict | None:
    """Past fights the model was tested on, from the last update."""
    p = APP_DIR / "model.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text(encoding="utf-8"))[0]["summary"]
    return {k: s[k] for k in ("from", "fights", "accuracy", "log_loss", "with_odds", "calibration")}


def run_update(app, download: bool = True) -> None:
    """Get new results and cards, retrain, then swap the new data in. The old data keeps serving if this fails."""
    from . import update
    app.state.update = {"state": "running", "at": db.now()}
    try:
        got = {}
        report = update.run(download=download, on_store=lambda st: got.update(st=st))
        app.state.store, app.state.live, app.state.backtest = got["st"], Live(got["st"]), backtest()
        app.state.update = {"state": "done", "at": db.now(), "new_results": report["new_results"], "new_predictions": report["new_predictions"]}
    except Exception as e:  # a scheduled run has nobody to raise to, so the reason goes in /v1/health
        app.state.update = {"state": "failed", "at": db.now(), "why": f"{type(e).__name__}: {e}"}


def start_update(app) -> bool:
    if not _updating.acquire(blocking=False):
        return False
    app.state.update = {"state": "running", "at": db.now()}

    def work():
        try:
            run_update(app)
        finally:
            _updating.release()
    threading.Thread(target=work, daemon=True).start()
    return True


@router.post("/update", status_code=202)
def update_now(request: Request):
    """Get new results, retrain and grade the saved predictions. This takes a few minutes, and /v1/health shows the progress."""
    if not start_update(request.app):
        raise HTTPException(409, {"message": "An update is already running."})
    return request.app.state.update


def schedule(app, hours: float) -> threading.Event:
    stop = threading.Event()

    def loop():
        p = APP_DIR / "cards.json"  # rewritten by every update, so a restart does not start the wait over
        age = time.time() - p.stat().st_mtime if p.exists() else float("inf")
        wait = max(60, hours * 3600 - age)
        while not stop.wait(wait):
            start_update(app)
            wait = hours * 3600
    threading.Thread(target=loop, daemon=True).start()
    return stop
