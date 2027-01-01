"""Pre-fight features.

Fights are replayed in date order. All rows for a date are written before that date's results are
applied. /matchup uses the same snapshot code as the training rows.
"""
import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

NAN = float("nan")
ELO_START, ELO_K = 1500.0, 40.0
# League averages per minute or per attempt. Small samples are pulled towards these, so one good
# round on debut doesn't read as an elite career rate.
PRIOR = {"sig": 3.6, "acc": 0.44, "td15": 1.4, "tdacc": 0.38, "ctrl": 0.2, "kd15": 0.3}
PRIOR_MIN = 15.0
_SUMS = ["kd", "sub_att", "sig_landed", "sig_attempted", "td_landed", "td_attempted"]


@dataclass
class State:
    fights: int = 0
    wins: int = 0
    losses: int = 0
    streak: int = 0  # positive = winning, negative = losing
    ko_wins: int = 0
    sub_wins: int = 0
    ko_losses: int = 0
    title_fights: int = 0
    elo: float = ELO_START
    last_date: pd.Timestamp | None = None
    cage_seconds: float = 0.0
    recent: list = field(default_factory=list)  # results of last 5: 1 win, 0 loss, .5 draw
    stat_seconds: float = 0.0  # only fights that have strike data
    ctrl_base: float = 0.0     # only fights that have control time
    ctrl: float = 0.0
    opp_ctrl: float = 0.0
    own: dict = field(default_factory=lambda: defaultdict(float))
    opp: dict = field(default_factory=lambda: defaultdict(float))
    rating: float = ELO_START  # like elo, but moves faster early on and after finishes
    opp_ratings: list = field(default_factory=list)
    form: float = 0.0          # recent results weighted by how surprising they were
    adj_strike: float = 0.0    # striking margin per minute beyond what the opponent usually allows
    adj_grapple: float = 0.0   # same for control share
    last_ko_loss: pd.Timestamp | None = None


def _shrink(total, n, prior, k):
    return (total + prior * k) / (n + k)


def _margins(s: "State") -> tuple[float, float]:
    """Shrunk striking margin per minute and control margin."""
    mins = s.stat_seconds / 60
    return ((s.own["sig_landed"] - s.opp["sig_landed"]) / (mins + PRIOR_MIN),
            (s.ctrl - s.opp_ctrl) / (s.ctrl_base + PRIOR_MIN * 60))


def _div(a, b, scale=1.0):
    return a / b * scale if b else NAN


def snapshot(s: State, bio: dict, date: pd.Timestamp) -> dict:
    """Features for one fighter going into a fight. Unknown is null, never zero."""
    mins = s.stat_seconds / 60
    dob = bio.get("dob")
    return {
        "elo": s.elo,
        "ufc_fights": s.fights,
        "ufc_wins": s.wins,
        "ufc_losses": s.losses,
        "win_pct": _div(s.wins, s.fights),
        "last5_win_pct": _div(sum(s.recent), len(s.recent)),
        "streak": s.streak,
        "finish_win_pct": _div(s.ko_wins + s.sub_wins, s.wins),
        "ko_wins": s.ko_wins,
        "sub_wins": s.sub_wins,
        "ko_losses": s.ko_losses,
        "title_fights": s.title_fights,
        "days_since_last_fight": (date - s.last_date).days if s.last_date is not None else NAN,
        "avg_fight_minutes": _div(s.cage_seconds / 60, s.fights),
        "age": (date - dob).days / 365.25 if pd.notna(dob) else NAN,
        "height_in": bio.get("height_in", NAN),
        "reach_in": bio.get("reach_in", NAN),
        "sig_landed_per_min": _div(s.own["sig_landed"], mins),
        "sig_absorbed_per_min": _div(s.opp["sig_landed"], mins),
        "sig_accuracy": _div(s.own["sig_landed"], s.own["sig_attempted"]),
        "sig_defense": 1 - _div(s.opp["sig_landed"], s.opp["sig_attempted"]),
        "kd_per_15": _div(s.own["kd"], mins, 15),
        "td_per_15": _div(s.own["td_landed"], mins, 15),
        "td_accuracy": _div(s.own["td_landed"], s.own["td_attempted"]),
        "td_defense": 1 - _div(s.opp["td_landed"], s.opp["td_attempted"]),
        "sub_att_per_15": _div(s.own["sub_att"], mins, 15),
        "ctrl_share": _div(s.ctrl, s.ctrl_base),
        "ctrl_against_share": _div(s.opp_ctrl, s.ctrl_base),
        "rating": s.rating,
        "opp_rating": _shrink(sum(s.opp_ratings), len(s.opp_ratings), ELO_START, 2),
        "form": s.form,
        "adj_strike": s.adj_strike,
        "adj_grapple": s.adj_grapple,
        "strike_margin": _margins(s)[0],
        "ctrl_margin": _margins(s)[1],
        "sig_rate_s": _shrink(s.own["sig_landed"], mins, PRIOR["sig"], PRIOR_MIN),
        "sig_absorbed_s": _shrink(s.opp["sig_landed"], mins, PRIOR["sig"], PRIOR_MIN),
        "sig_acc_s": _shrink(s.own["sig_landed"], s.own["sig_attempted"], PRIOR["acc"], 60),
        "sig_def_s": 1 - _shrink(s.opp["sig_landed"], s.opp["sig_attempted"], PRIOR["acc"], 60),
        "td_rate_s": _shrink(s.own["td_landed"], mins / 15, PRIOR["td15"], 1),
        "td_def_s": 1 - _shrink(s.opp["td_landed"], s.opp["td_attempted"], PRIOR["tdacc"], 5),
        "kd_rate_s": _shrink(s.own["kd"], mins / 15, PRIOR["kd15"], 1),
        "kd_against_s": _shrink(s.opp["kd"], mins / 15, PRIOR["kd15"], 1),
        "win_pct_s": _shrink(s.wins, s.wins + s.losses, 0.5, 3),
        "log_fights": math.log1p(s.fights),
        "over_33": max((date - dob).days / 365.25 - 33, 0) if pd.notna(dob) else NAN,
        "long_layoff": float(s.last_date is not None and (date - s.last_date).days > 420),
        "recent_ko_loss": float(s.last_ko_loss is not None and (date - s.last_ko_loss).days < 400),
        "southpaw": float(bio["stance"] == "Southpaw") if pd.notna(bio.get("stance")) else NAN,
    }


def _apply(s: State, row, opp_elo: float, opp_pre: tuple) -> None:
    """Fold one finished fight into a fighter's history."""
    opp_rating, opp_strike, opp_ctrl_margin = opp_pre
    score = {"win": 1.0, "loss": 0.0, "draw": 0.5}.get(row.result)
    s.fights += 1
    s.title_fights += bool(row.is_title_fight)
    s.last_date = row.date
    if pd.notna(row.duration_seconds):
        s.cage_seconds += row.duration_seconds
    if score is not None:  # a no contest counts as experience but not as a result
        s.elo += ELO_K * (score - 1 / (1 + 10 ** ((opp_elo - s.elo) / 400)))
        s.recent = (s.recent + [score])[-5:]
        surprise = score - 1 / (1 + 10 ** ((opp_rating - s.rating) / 400))
        finish = 1.25 if row.method in ("KO/TKO", "Submission") else 1.0
        s.rating += (80 if s.fights <= 5 else 50) * finish * surprise
        s.form = 0.6 * s.form + 0.4 * surprise
        s.opp_ratings.append(opp_rating)
    if row.result == "loss" and row.method == "KO/TKO":
        s.last_ko_loss = row.date
    if row.result == "win":
        s.wins += 1
        s.streak = max(s.streak, 0) + 1
        s.ko_wins += row.method == "KO/TKO"
        s.sub_wins += row.method == "Submission"
    elif row.result == "loss":
        s.losses += 1
        s.streak = min(s.streak, 0) - 1
        s.ko_losses += row.method == "KO/TKO"
    elif row.result == "draw":
        s.streak = 0
    if pd.notna(row.sig_landed) and pd.notna(row.opp_sig_landed) and pd.notna(row.duration_seconds):
        s.stat_seconds += row.duration_seconds
        mins = max(row.duration_seconds / 60, 2.5)  # a 20-second finish isn't a pace
        margin = (row.sig_landed - row.opp_sig_landed) / mins
        s.adj_strike = 0.65 * s.adj_strike + 0.35 * (margin + opp_strike)
        for c in _SUMS:
            s.own[c] += getattr(row, c)
            s.opp[c] += getattr(row, f"opp_{c}")
        if pd.notna(row.ctrl_seconds) and pd.notna(row.opp_ctrl_seconds):
            s.ctrl_base += row.duration_seconds
            s.ctrl += row.ctrl_seconds
            s.opp_ctrl += row.opp_ctrl_seconds
            share = (row.ctrl_seconds - row.opp_ctrl_seconds) / max(row.duration_seconds, 150)
            s.adj_grapple = 0.65 * s.adj_grapple + 0.35 * (share + opp_ctrl_margin)


def pair_features(fa: dict, fb: dict, stance_a, stance_b) -> dict:
    # Profiles get filled in later for fighters who stick around, so having only ONE side's reach
    # missing predicts a loss (that side wins ~16% of the time). Blank both sides so the gap
    # can't act as a label.
    for k in ("age", "height_in", "reach_in", "over_33", "southpaw"):
        if pd.isna(fa[k]) or pd.isna(fb[k]):
            fa[k] = fb[k] = NAN
    if pd.isna(stance_a) or pd.isna(stance_b):
        stance_a = stance_b = None
    out = {f"a_{k}": v for k, v in fa.items()} | {f"b_{k}": v for k, v in fb.items()}
    out |= {f"diff_{k}": fa[k] - fb[k] for k in fa}
    out["a_stance"], out["b_stance"] = stance_a, stance_b
    return out


def swap_corners(fight_id: str) -> bool:
    """Stable coin flip. The source lists winners first (always, before 2010), so its
    ordering gives away the answer."""
    return hashlib.sha256(fight_id.encode()).digest()[0] % 2 == 1


def build(tables: dict) -> tuple[pd.DataFrame, dict[str, State], dict]:
    """Return (model table, current state per fighter, fighter bios)."""
    bios = tables["fighters"].set_index("fighter_id").to_dict("index")
    states: dict[str, State] = defaultdict(State)
    fights = tables["fights"].sort_values(["date", "card_position"], ascending=[True, False])
    sides = {}
    for row in tables["fighter_fights"].itertuples(index=False):
        sides[(row.fight_id, row.fighter_id)] = row

    out = []
    for date, card in fights.groupby("date", sort=True):
        card = list(card.itertuples(index=False))
        for f in card:
            if f.result != "win":
                continue
            a, b, na, nb = f.fighter_1_id, f.fighter_2_id, f.fighter_1, f.fighter_2
            if swap_corners(f.fight_id):
                a, b, na, nb = b, a, nb, na
            out.append({
                "fight_id": f.fight_id, "date": date, "event": f.event,
                "a_id": a, "a_name": na, "b_id": b, "b_name": nb,
                "target_a_win": int(f.winner_id == a), "target_method": f.method,
                "target_round": f.round, "target_duration_seconds": f.duration_seconds,
                "weight_class": f.weight_class, "weight_limit_lbs": f.weight_limit_lbs,
                "is_womens": f.is_womens, "is_title_fight": f.is_title_fight,
                "scheduled_rounds": f.scheduled_rounds,
                **pair_features(snapshot(states[a], bios[a], date),
                                snapshot(states[b], bios[b], date),
                                bios[a].get("stance"), bios[b].get("stance")),
            })
        for f in card:
            a, b = f.fighter_1_id, f.fighter_2_id
            elo_a, elo_b = states[a].elo, states[b].elo
            pre_a, pre_b = ((states[x].rating, *_margins(states[x])) for x in (a, b))
            _apply(states[a], sides[(f.fight_id, a)], elo_b, pre_b)
            _apply(states[b], sides[(f.fight_id, b)], elo_a, pre_a)
    return pd.DataFrame(out), dict(states), bios
