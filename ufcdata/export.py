"""Write the data files the web app loads (app/*.json)."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .collect import apps, clean, espn, upcoming
from .modeling import archetypes, experiments, features, model, ratings
from .tracking import ledger

APP_DIR = Path(__file__).resolve().parent.parent / "app"
RECORD_FROM = 2023  # earlier years were used to choose the model
DATED = {"age", "over_33", "long_layoff", "recent_ko_loss"}  # the app works these out itself
BIO = {"reach_in", "height_in"}
SHOWN = ["sig_landed_per_min", "sig_absorbed_per_min", "sig_accuracy", "sig_defense",
         "td_per_15", "td_defense", "ctrl_share"]
COUNTS = ["ufc_wins", "ko_wins", "sub_wins", "elo"]
STATS = list(dict.fromkeys(
    [f for f in model.FEATURES if f not in DATED | BIO and f not in model.CORNER]
    + model.METHOD_SIDE + COUNTS + SHOWN))


def _num(x, digits=4):
    return None if x is None or pd.isna(x) else round(float(x), digits)


def _day(d):
    return None if d is None or pd.isna(d) else str(d.date())


def _lines(path: Path, rows: list) -> None:
    body = ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                      for r in rows)
    tmp = path.with_suffix(".tmp")  # a half-written file would stop the server from starting
    tmp.write_text(f"[\n{body}\n]\n", encoding="utf-8")
    os.replace(tmp, path)


def fighter(fid: str, name: str, st, last, womens: bool, limit, booked: bool = False) -> dict:
    s, bio = st.states.get(fid) or features.State(), st.bios.get(fid, {})
    snap = features.snapshot(s, bio, s.last_date or pd.Timestamp.today())
    away = s.last_date and not booked and pd.Timestamp.today() - s.last_date > ratings.AWAY
    snap |= st.ratings.of(fid, s.fights, s.last_date + ratings.AFTER if away else None).iloc[0].to_dict()
    text = lambda k: bio[k] if isinstance(bio.get(k), str) else None
    return {"id": fid, "name": name, "nick": text("nickname"), "stance": text("stance"),
            "dob": _day(bio.get("dob")), "height": _num(bio.get("height_in")),
            "reach": _num(bio.get("reach_in")), "w": int(womens), "limit": _num(limit),
            "rec": [s.wins, s.losses, s.fights - s.wins - s.losses], "last": _day(s.last_date),
            "ko": _day(s.last_ko_loss), "opp": None if last is None else last["opponent_id"],
            "s": [_num(snap[k]) for k in STATS]}


def cards(st, events: list[dict]) -> tuple[list, dict, list]:
    """Upcoming cards with predictions, entrants who have never fought in the UFC, and lines for the ledger."""
    resolve, out, new, lines = clean._Resolver(st.tables["fighters"]), [], {}, []
    odds = espn.market(st.espn).set_index("cid")
    v2 = model.train(st.tables["model_fights"], spec=model.V2)
    ours = st.espn["athletes"].dropna(subset="fighter_id").set_index("espn_id").fighter_id
    taken = set(ours)
    for card in upcoming.cards(events):
        when, ahead, started = pd.Timestamp(card["date"]), [], card.pop("started")
        for f in card["fights"]:
            for side in "ab":
                eid = f.pop(f"{side}_espn")
                fid = ours.get(eid)
                if not fid:
                    fid = resolve(f[side], f["limit"], when)
                    if fid in taken:  # a namesake: that profile already belongs to another ESPN athlete
                        fid = None
                if fid not in st.states:  # their fights elsewhere are filed under the ESPN id
                    bio = st.bios.get(fid, {})
                    fid = "e" + eid
                    new[fid] = (f[side], f["womens"], f["limit"])
                    st.bios.setdefault(fid, bio | {"name": f[side]})
                f[f"{side}_id"], f[f"{side}_espn"] = fid, eid
            if any(s and s.last_date >= when for s in map(st.states.get, (f["a_id"], f["b_id"]))):
                continue  # already fought, or it was called off and ESPN never closed the card
            ahead.append(f)
            row = st.predict_row(f["a_id"], f["b_id"], when, f["limit"], f["womens"], f["rounds"], "a", f["top"])
            p = model.predict(st.model, row).iloc[0]
            f["p"] = _num(p["a_win"], 6)
            f["how"] = [_num(p[f"{s}_{m}"], 6) for s in "ab" for m in model.METHODS]
            line = odds.loc[f["cid"]] if f["cid"] in odds.index else None
            # A line is only good for the two fighters it was set for
            if line is not None and (line.red_id, line.blue_id) == (f["a_espn"], f["b_espn"]):
                f["odds"] = {"p": _num(line.p_red), "a": _num(line.red_dec, 3), "b": _num(line.blue_dec, 3), "book": line.book}
            o, red, blue = f.get("odds", {}), f.pop("a_espn"), f.pop("b_espn")
            if started:
                continue
            lines.append({"starts": card["start"], "date": card["date"], "event": card["event"], "cid": f["cid"],
                          "red_espn": red, "blue_espn": blue, "red": f["a"], "blue": f["b"],
                          "v3": round(f["p"], 4), "v2": _num(model.predict(v2, row).a_win.iloc[0]), "market": o.get("p"),
                          "red_odds": o.get("a"), "blue_odds": o.get("b"), "book": o.get("book"),
                          "trained_through": st.model["trained_through"]})
        if ahead:
            out.append(card | {"fights": ahead})
    return out, new, lines


def past_fights(st, preds: pd.DataFrame) -> pd.DataFrame:
    """Past fights since RECORD_FROM with what each model said beforehand."""
    p = preds.rename(columns={"V.3": "a_win", "V.2": "v2"})[["fight_id", "a_win", "v2"]]
    b = st.tables["model_fights"].merge(p, on="fight_id")
    return b[b.date.dt.year >= RECORD_FROM].sort_values("date")


def record(b: pd.DataFrame) -> tuple[list, dict]:
    hit = (b.a_win > 0.5) == (b.target_a_win == 1)
    sure = np.maximum(b.a_win, 1 - b.a_win)
    debut = (b.a_ufc_fights == 0) | (b.b_ufc_fights == 0)
    bins = pd.cut(sure, [0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1])
    cal = pd.DataFrame({"said": sure, "won": hit}).groupby(bins, observed=True).agg(
        said=("said", "mean"), won=("won", "mean"), n=("won", "size"))
    y, o = b.target_a_win, b[b.market_a_win.notna()]

    def score(d, p):
        return {"acc": _num(((d[p] > .5) == (d.target_a_win == 1)).mean()), "loss": _num(experiments.loss(d[p], d.target_a_win).mean())}
    summary = {
        "from": RECORD_FROM, "fights": len(b), "accuracy": _num(hit.mean()),
        "log_loss": _num(experiments.loss(b.a_win, y).mean()),
        "debut": [_num(hit[debut].mean()), int(debut.sum())],
        "veterans": [_num(hit[~debut].mean()), int((~debut).sum())],
        "years": [[int(k), _num(v.mean()), len(v)] for k, v in hit.groupby(b.date.dt.year)],
        "calibration": [[_num(r.said), _num(r.won), int(r.n)] for r in cal.itertuples()],
        "with_odds": {"n": len(o), "v2": score(o, "v2"), "v3": score(o, "a_win"), "odds": score(o, "market_a_win")},
    }
    rows = [[str(r.date.date()), r.event, r.a_name, r.b_name, _num(r.a_win), int(r.target_a_win), r.target_method,
             _num(r.v2), _num(r.market_a_win), _num(r.market_a_odds, 3), _num(r.market_b_odds, 3)]
            for r in b.iloc[::-1].itertuples()]
    return rows, summary


def write(st, events: list[dict], board, preds, out: Path = APP_DIR) -> list[dict]:
    """Returns the lines to add to the ledger."""
    out.mkdir(exist_ok=True)
    fights = st.tables["fights"].set_index("fight_id")
    history = st.tables["fighter_fights"].sort_values("date")
    names = st.tables["fighters"].set_index("fighter_id")["name"]
    upcoming_cards, new, lines = cards(st, events)
    booked = {f[k] for c in upcoming_cards for f in c["fights"] for k in ("a_id", "b_id")}
    rows = []
    for fid, g in history.groupby("fighter_id"):
        last = g.iloc[-1]
        limits = fights.loc[g.fight_id, "weight_limit_lbs"].dropna()
        rows.append(fighter(fid, names[fid], st, last, fights.loc[last.fight_id, "is_womens"],
                            limits.iloc[-1] if len(limits) else None, fid in booked))
    kinds = archetypes.describe(history)
    for r in rows:
        r["arch"] = kinds.get(r["id"])  # None below five UFC fights
    rows += [fighter(fid, n, st, None, w, limit) for fid, (n, w, limit) in new.items()]
    rows.sort(key=lambda r: r["last"] or "9999", reverse=True)
    b = past_fights(st, preds)
    past, summary = record(b)
    _lines(out / "fighters.json", rows)
    _lines(out / "cards.json", upcoming_cards)
    _lines(out / "record.json", past)
    _lines(out / "experiments.json", json.loads(board.round(4).to_json(orient="records")))
    _lines(out / "compare.json", [apps.compare(ledger.LEDGER, b)])
    _lines(out / "model.json", [st.model | {"stats": STATS, "summary": summary,
                                            "archetypes": archetypes.NAMES, "habits": archetypes.RATES,
                                            "built": str(pd.Timestamp.today().date())}])
    print(f"{len(rows)} fighters, {len(upcoming_cards)} cards, {len(past)} past predictions -> {out}")
    return lines


def write_ledger(out: Path = APP_DIR) -> int:
    d = ledger.scored()
    d = d[d.done]
    _lines(out / "live.json", [[r.date, r.event, r.cid, r.red, r.blue, _num(r.v3), _num(r.v2), _num(r.market),
                                _num(r.red_odds, 3), _num(r.blue_odds, 3), _num(r.red_won, 0)]
                               for r in d.iloc[::-1].itertuples()])
    return len(d)
