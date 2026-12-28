import pandas as pd

from ufcdata.tracking.record import summarize_record


def test_odds_comparison_uses_only_priced_fights_and_counts_each_settled_bet():
    fights = pd.DataFrame({"a_win": [0.8, 0.6], "market": [0.4, None], "outcome": ["a", "b"]})
    picks = [
        {"fight_id": 1, "correct": True, "pick": {"correct": True, "stake": 10, "profit": 12}},
        {"fight_id": 1, "correct": False, "pick": {"correct": False, "stake": 5, "profit": -5}},
    ]
    record = summarize_record(fights, {}, picks)
    assert record["all"]["accuracy"] == 0.5
    assert record["against_odds"]["model"]["accuracy"] == 1
    assert record["against_odds"]["odds"]["accuracy"] == 0
    assert record["picks"] == {
        "made": 2, "graded": 1, "right": 1, "model_right": 1, "bets": 2, "staked": 15, "profit": 7,
    }
