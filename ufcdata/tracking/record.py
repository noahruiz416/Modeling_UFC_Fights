"""Score saved predictions and personal picks independently of the API and database."""

import numpy as np
import pandas as pd


def _score(p: pd.Series, a_won: pd.Series) -> dict:
    if not len(p):
        return {"fights": 0, "right": 0, "accuracy": None, "log_loss": None}
    winner_probability = np.where(a_won, p, 1 - p).astype(float).clip(1e-9)
    right = (p >= .5) == a_won
    return {
        "fights": len(p),
        "right": int(right.sum()),
        "accuracy": round(float(right.mean()), 4),
        "log_loss": round(float(-np.log(winner_probability).mean()), 4),
    }


def _pick_totals(picks: list[dict]) -> dict:
    # Picks arrive newest first. Count the last graded pick per fight, but every settled bet.
    latest = {}
    for row in picks:
        if row["pick"]["correct"] is not None:
            latest.setdefault(row["fight_id"], row)
    bets = [row["pick"] for row in picks if row["pick"]["profit"] is not None]
    return {
        "made": len(picks),
        "graded": len(latest),
        "right": sum(row["pick"]["correct"] for row in latest.values()),
        "model_right": sum(row["correct"] for row in latest.values()),
        "bets": len(bets),
        "staked": round(sum(b["stake"] for b in bets), 2),
        "profit": round(sum(b["profit"] for b in bets), 2),
    }


def summarize_record(fights: pd.DataFrame, sources: dict[str, pd.DataFrame], picks: list[dict]) -> dict:
    priced = fights[fights.market.notna()]
    a_won = priced.outcome == "a"
    return {
        "all": _score(fights.a_win, fights.outcome == "a"),
        **{name: _score(rows.a_win, rows.outcome == "a") for name, rows in sources.items()},
        "against_odds": {"model": _score(priced.a_win, a_won), "odds": _score(priced.market, a_won)},
        "picks": _pick_totals(picks),
    }
