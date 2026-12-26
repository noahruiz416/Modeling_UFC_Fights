"""Write the data files the web app loads (app/*.json)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import clean, features, model, upcoming

APP_DIR = Path(__file__).resolve().parent.parent / "app"
RECORD_FROM = 2023  # earlier years were used to choose the model
DATED = {"age", "over_33", "long_layoff", "recent_ko_loss"}  # the app works these out itself
BIO = {"reach_in", "height_in"}
SHOWN = ["sig_landed_per_min", "sig_absorbed_per_min", "sig_accuracy", "sig_defense",
         "td_per_15", "td_defense", "ctrl_share"]
COUNTS = ["ufc_wins", "ko_wins", "sub_wins", "elo"]
STATS = list(dict.fromkeys(
    [f for f in model.FEATURES if f not in DATED | BIO]
    + [f for f in model.METHOD_SIDE if not f.endswith("_share")] + COUNTS + SHOWN))


def _num(x, digits=4):
    return None if x is None or pd.isna(x) else round(float(x), digits)


def _day(d):
    return None if d is None or pd.isna(d) else str(d.date())


def _lines(path: Path, rows: list) -> None:
    body = ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                      for r in rows)
    path.write_text(f"[\n{body}\n]\n", encoding="utf-8")


def fighter(fid: str, name: str, st, last, womens: bool, limit) -> dict:
    s, bio = st.states.get(fid) or features.State(), st.bios.get(fid, {})
    snap = features.snapshot(s, bio, s.last_date or pd.Timestamp.today())
    text = lambda k: bio[k] if isinstance(bio.get(k), str) else None
    return {"id": fid, "name": name, "nick": text("nickname"), "stance": text("stance"),
            "dob": _day(bio.get("dob")), "height": _num(bio.get("height_in")),
            "reach": _num(bio.get("reach_in")), "w": int(womens), "limit": _num(limit),
            "rec": [s.wins, s.losses, s.fights - s.wins - s.losses], "last": _day(s.last_date),
            "ko": _day(s.last_ko_loss), "opp": None if last is None else last["opponent_id"],
            "s": [_num(snap[k]) for k in STATS]}


def cards(st) -> tuple[list, dict]:
    """Upcoming cards with predictions, and entrants who have never fought in the UFC."""
    resolve, out, new = clean._Resolver(st.tables["fighters"]), [], {}
    for card in upcoming.fetch():
        when = pd.Timestamp(card["date"])
        for f in card["fights"]:
            for side in "ab":
                fid = resolve(f[side], f["limit"])
                f[f"{side}_id"] = fid
                st.bios.setdefault(fid, {"name": f[side]})
                if fid not in st.states:
                    new[fid] = (f[side], f["womens"], f["limit"])
            p = st.predict(f["a_id"], f["b_id"], when, f["limit"], f["womens"], f["rounds"])
            f["p"] = _num(p["a_win"], 6)
            f["how"] = [_num(p[f"{s}_{m}"], 6) for s in "ab" for m in model.METHODS]
        out.append(card)
    return out, new


def record(st) -> tuple[list, dict]:
    """Past fights, each predicted by a model trained only on earlier years."""
    b = model.backtest(st.tables["model_fights"], RECORD_FROM)
    hit = (b.a_win > 0.5) == (b.target_a_win == 1)
    sure = np.maximum(b.a_win, 1 - b.a_win)
    debut = (b.a_ufc_fights == 0) | (b.b_ufc_fights == 0)
    bins = pd.cut(sure, [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 1])
    cal = pd.DataFrame({"said": sure, "won": hit}).groupby(bins, observed=True).agg(
        said=("said", "mean"), won=("won", "mean"), n=("won", "size"))
    y = b.target_a_win
    summary = {
        "from": RECORD_FROM, "fights": len(b), "accuracy": _num(hit.mean()),
        "log_loss": _num(-np.log(np.where(y == 1, b.a_win, 1 - b.a_win)).mean()),
        "debut": [_num(hit[debut].mean()), int(debut.sum())],
        "veterans": [_num(hit[~debut].mean()), int((~debut).sum())],
        "years": [[int(k), _num(v.mean()), len(v)] for k, v in hit.groupby(b.date.dt.year)],
        "calibration": [[_num(r.said), _num(r.won), int(r.n)] for r in cal.itertuples()],
    }
    rows = [[str(r.date.date()), r.event, r.a_name, r.b_name, _num(r.a_win), int(r.target_a_win),
             r.target_method] for r in b.iloc[::-1].itertuples()]
    return rows, summary


def write(st, out: Path = APP_DIR) -> None:
    out.mkdir(exist_ok=True)
    fights = st.tables["fights"].set_index("fight_id")
    history = st.tables["fighter_fights"].sort_values("date")
    names = st.tables["fighters"].set_index("fighter_id")["name"]
    upcoming_cards, new = cards(st)
    rows = []
    for fid, g in history.groupby("fighter_id"):
        last = g.iloc[-1]
        limits = fights.loc[g.fight_id, "weight_limit_lbs"].dropna()
        rows.append(fighter(fid, names[fid], st, last, fights.loc[last.fight_id, "is_womens"],
                            limits.iloc[-1] if len(limits) else None))
    rows += [fighter(fid, n, st, None, w, limit) for fid, (n, w, limit) in new.items()]
    rows.sort(key=lambda r: r["last"] or "9999", reverse=True)
    past, summary = record(st)
    _lines(out / "fighters.json", rows)
    _lines(out / "cards.json", upcoming_cards)
    _lines(out / "record.json", past)
    _lines(out / "model.json", [st.model | {"stats": STATS, "summary": summary,
                                            "built": str(pd.Timestamp.today().date())}])
    print(f"{len(rows)} fighters, {len(upcoming_cards)} cards, {len(past)} past predictions -> {out}")
