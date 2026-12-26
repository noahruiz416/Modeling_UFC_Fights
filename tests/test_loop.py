import pandas as pd
import pytest

from ufcdata import apps, espn, experiments, ledger, ratings, store, upcoming

DAY = pd.Timestamp


def _tables(built):
    return built[0] | {"model_fights": built[2]}


def _line(**k):
    return {"starts": "2030-01-10T22:00Z", "date": "2030-01-10", "event": "E", "cid": "1", "red_espn": "10", "blue_espn": "20",
            "red": "R", "blue": "B", "v3": .6, "v2": .5, "market": None, "red_odds": None, "blue_odds": None,
            "book": None, "trained_through": "2030-01-01"} | k


def test_ledger_stops_at_the_start_and_scores_the_last_line(tmp_path):
    at = lambda s: DAY(s, tz="UTC")
    assert ledger.add_predictions([_line()], at("2030-01-08"), tmp_path) == 1
    assert ledger.add_predictions([_line()], at("2030-01-09"), tmp_path) == 0  # nothing changed
    assert ledger.add_predictions([_line(v3=.4, market=.55)], at("2030-01-10 12:00"), tmp_path) == 1
    assert ledger.add_predictions([_line(v3=.99)], at("2030-01-10 22:00"), tmp_path) == 0  # too late
    done = pd.DataFrame([["1", "2030-01-10", "20"], ["2", "2030-01-10", "5"]], columns=["cid", "date", "winner"])
    assert ledger.add_results(done, tmp_path) == 1 and ledger.add_results(done, tmp_path) == 0
    d = ledger.scored(tmp_path)
    assert (len(d), d.v3[0], d.red_won[0]) == (1, .4, 0)


def test_ledger_writes_a_new_line_when_a_card_moves(tmp_path):
    t = DAY("2030-01-08", tz="UTC")
    ledger.add_predictions([_line()], t, tmp_path)
    assert ledger.add_predictions([_line(starts="2030-02-10T22:00Z", date="2030-02-10")], t, tmp_path) == 1


def test_draws_and_late_replacements_are_not_scored(tmp_path):
    t = DAY("2030-01-08", tz="UTC")
    ledger.add_predictions([_line(), _line(cid="2")], t, tmp_path)
    ledger.add_results(pd.DataFrame([["1", "d", None], ["2", "d", "99"]], columns=["cid", "date", "winner"]), tmp_path)
    d = ledger.scored(tmp_path).set_index("cid")
    assert d.loc["1", "done"] and pd.isna(d.loc["1", "red_won"])
    assert not d.loc["2", "done"] and pd.isna(d.loc["2", "red_won"])


def test_odds():
    o = pd.DataFrame([["1", DAY("2030-01-10"), "10", "20", "DraftKings", -200, 170, None, None],
                      ["2", DAY("2030-01-10"), "11", "21", "DraftKings", -200, -900, None, None]], columns=espn.ODDS)
    m = espn.market({"odds": o})
    assert list(m.cid) == ["1"]  # the second line has an impossible margin
    assert m.p_red[0] == pytest.approx((2 / 3) / (2 / 3 + 1 / 2.7))
    assert (m.red_dec[0], m.blue_dec[0]) == (1.5, pytest.approx(2.7))
    assert espn._american("EVEN") == 100 and espn._american("OFF") is None


def test_ratings_only_use_earlier_fights(built):
    """Changing a later result must not move any rating given to an earlier fight."""
    t, none = _tables(built), espn.load(store.Path("/nowhere"))
    before = ratings.build(t["model_fights"], t, none).set_index("fight_id")
    changed = dict(t)
    f, a = t["fights"].copy(), t["fighter_fights"].copy()
    f.loc[f.fight_id == "f4", "winner_id"] = "al"
    a.loc[a.fight_id == "f4", ["sig_landed", "kd", "td_landed"]] = 99
    changed |= {"fights": f, "fighter_fights": a}
    after = ratings.build(t["model_fights"], changed, none).set_index("fight_id")
    pd.testing.assert_frame_equal(before, after)
    assert before.loc["f4", "diff_abt"] != 0  # by then both have history


def test_outside_fights_reach_the_right_fighter(built):
    t = _tables(built)
    bout = lambda cid, d, x, y, w: [cid, "ev" + cid, "lfa", DAY(d), x, y, w]
    e = {"athletes": pd.DataFrame([["1", "al"]], columns=["espn_id", "fighter_id"]), "odds": pd.DataFrame(columns=espn.ODDS),
         "bouts": pd.DataFrame([bout("a", "2018-01-01", "1", "77", 1.), bout("b", "2018-02-01", "78", "1", 1.),
                                bout("c", "2018-03-01", "1", "79", .5), bout("d", "2020-01-20", "1", "79", 1.)],
                               columns=espn.BOUTS)}
    pre = ratings.pre_ufc(ratings.all_bouts(t, e)).loc["al"]
    assert (pre.pn, pre.pw, pre.pl, pre.major) == (3, 1, 1, 3)  # the draw is no loss, the later fight is left out


def test_other_app_page():
    page = ('<p class="text-base x">UFC 1</p><p class="text-sm y">Dec 12, 2026</p>'
            '<div data-fight="" data-fighter1="A O&#x27;B" data-fighter2="C" data-predicted-winner="C" data-actual-winner="C">'
            'Model score <!-- -->61/100 Model score 61')
    r = apps.parse(page).iloc[0]
    assert (r.date, r.a, r.pick, r.score) == ("2026-12-12", "A O'B", "C", 61)


def test_cards_put_the_red_corner_first():
    who = lambda n, i, o: {"id": i, "order": o, "athlete": {"displayName": n}}
    c = lambda cid, *k: {"id": cid, "competitors": list(k), "type": {"abbreviation": "W Flyweight"}, "status": {"type": {}}}
    ev = {"id": "9", "name": "UFC 1", "date": "2030-01-11T03:00Z", "status": {"type": {}},
          "competitions": [c("1", who("X", "1", 2), who("Y", "2", 1)), c("2", who("TBA", "3", 1), who("Z", "4", 2)),
                           c("3", who("P", "5", 1), who("Q", "6", 2))]}
    [card] = upcoming.cards([ev])
    assert card["date"] == "2030-01-10" and [f["cid"] for f in card["fights"]] == ["3", "1"]
    assert (card["fights"][1]["a"], card["fights"][1]["womens"], card["fights"][1]["limit"]) == ("Y", True, 125)


def test_the_model_never_sees_the_odds_or_the_result():
    used = [f for spec in experiments.EXPERIMENTS.values() for g in spec["groups"].values() for f in g]
    assert not [f for f in used if f.startswith(("market", "target"))]
