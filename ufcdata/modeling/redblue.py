"""The R_/B_ layout of data.csv from WarrierRajeev/UFC-Predictions (144 columns, same order).

Averages are exponentially weighted over a fighter's earlier fights: each new fight counts half
(avg = 0.5 * avg + 0.5 * latest). Every fight on a date is written before any result from that
date is applied.
"""
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from .features import NAN, swap_corners

# Until this date the source always lists the winner first, so real corners are unknown.
CORNERS_KNOWN_FROM = pd.Timestamp("2010-03-21")

_PCT = ["SIG_STR_pct", "TD_pct"]
_STRIKES = {"SIG_STR": "sig", "TOTAL_STR": "total", "TD": "td", "HEAD": "head", "BODY": "body",
            "LEG": "leg", "DISTANCE": "distance", "CLINCH": "clinch", "GROUND": "ground"}
_STATS = (["KD", *_PCT, "SUB_ATT", "REV"]
          + [f"{s}_{x}" for s in _STRIKES for x in ("att", "landed")] + ["CTRL_time(seconds)"])
_AVG = [f"avg_{side}{s}" for s in _STATS for side in ("", "opp_")]
# The source layout orders att/landed as: own att, own landed, opp att, opp landed.
_AVG = (_AVG[:10]
        + [f"avg_{side}{s}_{x}" for s in _STRIKES for side in ("", "opp_") for x in ("att", "landed")]
        + _AVG[-2:])
_METHODS = {"Decision - Majority": "win_by_Decision_Majority",
            "Decision - Split": "win_by_Decision_Split",
            "Decision - Unanimous": "win_by_Decision_Unanimous", "KO/TKO": "win_by_KO/TKO",
            "Submission": "win_by_Submission",
            "TKO - Doctor's Stoppage": "win_by_TKO_Doctor_Stoppage"}
_COUNTS = ["total_rounds_fought", "total_title_bouts", "current_win_streak",
           "current_lose_streak", "longest_win_streak", "wins", "losses", "draw"]
_TIME = "total_time_fought(seconds)"  # an average despite the name, as in the original
_BIO = ["Stance", "Height_cms", "Reach_cms", "Weight_lbs"]
_SIDE = _AVG + [_TIME] + _COUNTS + list(_METHODS.values()) + _BIO
COLUMNS = (["R_fighter", "B_fighter", "Referee", "date", "location", "Winner", "title_bout",
            "weight_class"] + [f"B_{c}" for c in _SIDE] + [f"R_{c}" for c in _SIDE]
           + ["B_age", "R_age"])


@dataclass
class History:
    avg: dict = field(default_factory=dict)
    n: dict = field(default_factory=lambda: defaultdict(int))
    last_date: pd.Timestamp | None = None


def _stats(row, prefix: str) -> dict:
    """One fighter's totals for one fight, under the original column names."""
    get = lambda c: getattr(row, prefix + c)
    out = {"KD": get("kd"), "SUB_ATT": get("sub_att"), "REV": get("rev"),
           "CTRL_time(seconds)": get("ctrl_seconds")}
    for name, col in _STRIKES.items():
        out[f"{name}_att"], out[f"{name}_landed"] = get(f"{col}_attempted"), get(f"{col}_landed")
    for name in ("SIG_STR", "TD"):
        att = out[f"{name}_att"]
        out[f"{name}_pct"] = out[f"{name}_landed"] / att if att else 0.0
    return out


def _apply(h: History, row, method_raw: str, title: bool) -> None:
    new = {f"avg_{k}": v for k, v in _stats(row, "").items()}
    new |= {f"avg_opp_{k}": v for k, v in _stats(row, "opp_").items()}
    new[_TIME] = row.duration_seconds
    for k, v in new.items():
        if pd.notna(v):  # untracked stats leave the average alone
            h.avg[k] = 0.5 * h.avg[k] + 0.5 * v if k in h.avg else float(v)
    n = h.n
    n["total_rounds_fought"] += row.round
    n["total_title_bouts"] += title
    if row.result == "win":
        n["wins"] += 1
        n["current_win_streak"] += 1
        n["current_lose_streak"] = 0
        n["longest_win_streak"] = max(n["longest_win_streak"], n["current_win_streak"])
        if method_raw in _METHODS:
            n[_METHODS[method_raw]] += 1
    elif row.result == "loss":
        n["losses"] += 1
        n["current_lose_streak"] += 1
        n["current_win_streak"] = 0
    elif row.result == "draw":  # a no contest changes neither record nor streak
        n["draw"] += 1
        n["current_win_streak"] = n["current_lose_streak"] = 0
    h.last_date = row.date


def _side(h: History, bio: dict, date: pd.Timestamp) -> dict:
    dob, stance = bio.get("dob"), bio.get("stance")
    return {
        **{c: h.avg.get(c, NAN) for c in _AVG + [_TIME]},
        **{c: h.n.get(c, 0) for c in _COUNTS + list(_METHODS.values())},
        "Stance": stance if pd.notna(stance) else None,
        "Height_cms": bio.get("height_in", NAN) * 2.54,
        "Reach_cms": bio.get("reach_in", NAN) * 2.54,
        "Weight_lbs": bio.get("listed_weight_lbs", NAN),
        "age": (date - dob).days // 365.25 if pd.notna(dob) else NAN,
    }


def make_row(red: dict, blue: dict, blank_one_sided: bool = True, **context) -> dict:
    if blank_one_sided:  # see features.pair_features: a one-sided gap predicts a loss
        for k in ("Stance", "Height_cms", "Reach_cms", "Weight_lbs", "age"):
            if pd.isna(red[k]) or pd.isna(blue[k]):
                red[k] = blue[k] = None if k == "Stance" else NAN
    row = context | {f"B_{k}": v for k, v in blue.items()} | {f"R_{k}": v for k, v in red.items()}
    return {c: row.get(c) for c in COLUMNS}


def weight_label(weight_class, womens: bool) -> str:
    # Bouts with no stated class (superfights, early tournaments) are catch/open weight.
    return ("Women" if womens else "") + (weight_class or "CatchWeight").replace(" ", "")


def build(tables: dict, fix_leaks: bool = True) -> tuple[pd.DataFrame, dict[str, History]]:
    """Newest fights first. fix_leaks=False reproduces the original file, winner-in-red bias included."""
    bios = tables["fighters"].set_index("fighter_id").to_dict("index")
    locations = tables["events"].set_index("event_id")["location"]
    hist: dict[str, History] = defaultdict(History)
    sides = {(r.fight_id, r.fighter_id): r for r in tables["fighter_fights"].itertuples(index=False)}
    fights = tables["fights"].sort_values(["date", "card_position"], ascending=[True, False])
    out = []
    for date, card in fights.groupby("date", sort=True):
        card = list(card.itertuples(index=False))
        for f in card:
            r, b, nr, nb = f.fighter_1_id, f.fighter_2_id, f.fighter_1, f.fighter_2
            if fix_leaks and date < CORNERS_KNOWN_FROM and swap_corners(f.fight_id):
                r, b, nr, nb = b, r, nb, nr
            winner = "Draw" if f.result != "win" else "Red" if f.winner_id == r else "Blue"
            wc = f.weight_class if pd.notna(f.weight_class) else None
            out.append(make_row(
                _side(hist[r], bios[r], date), _side(hist[b], bios[b], date), fix_leaks,
                R_fighter=nr, B_fighter=nb, Referee=f.referee, date=date,
                location=locations[f.event_id], Winner=winner,
                title_bout=pd.notna(f.title_type), weight_class=weight_label(wc, f.is_womens)))
        for f in card:
            for fid in (f.fighter_1_id, f.fighter_2_id):
                _apply(hist[fid], sides[(f.fight_id, fid)], f.method_raw, pd.notna(f.title_type))
    return pd.DataFrame(out[::-1], columns=COLUMNS), dict(hist)
