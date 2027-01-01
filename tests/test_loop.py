import subprocess
import sys
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from ufcdata import export, store, update
from ufcdata.collect import apps, espn, upcoming
from ufcdata.modeling import experiments, model, ratings
from ufcdata.tracking import ledger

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


def test_an_announced_debutant_keeps_their_career_rating(built):
    """Nobody on their old cards has reached the UFC yet, but training rows do count those cards."""
    bout = lambda cid, d, y, w: [cid, "ev" + cid, "lfa", DAY(d), "99", y, w]
    e = {"athletes": pd.DataFrame(columns=["espn_id", "fighter_id"]), "odds": pd.DataFrame(columns=espn.ODDS),
         "bouts": pd.DataFrame([bout("a", "2018-01-01", "71", 1.), bout("b", "2019-01-01", "72", 1.)], columns=espn.BOUTS)}
    r = ratings.Current(_tables(built), e, DAY("2020-06-01")).of("e99", 0).iloc[0]
    assert r.abt > 0 and r.prew > 0


def test_retired_fighters_keep_the_ratings_they_left_with(built):
    t, none, today = _tables(built), espn.load(store.Path("/nowhere")), DAY("2030-01-01")
    r = ratings.Current(t, none, today, ratings.form(t, none, today))
    last = max(built[3]["al"].last_date, built[3]["bo"].last_date)
    then, now = (r.of("al", 3, d).iloc[0] for d in (last + ratings.AFTER, today))
    exact = ratings.Current(t, none, (last + ratings.AFTER).to_period("M").start_time).of("al", 3).iloc[0]
    pd.testing.assert_series_equal(then, exact, atol=1e-4)
    assert abs(then.pm_bt) > abs(now.pm_bt) > 0  # today's has faded


def _flat_model(*_, spec=model.V3, **__):
    """Every input counts the same. The fixture has too few fights to train on."""
    names, n = [f for g in spec["groups"].values() for f in g], len(model.METHOD_FEATURES)
    return {"features": names, "coef": [.01] * len(names), "groups": spec["groups"], "methods": model.METHODS,
            "method_mean": [0] * n, "method_sd": [1] * n, "method_coef": [[0] * n] * 3, "method_intercept": [0] * 3,
            "trained_through": "2020-03-01"}


def _event(cid, red, blue, start="2030-01-10T22:00Z"):
    """An announced card with one fight. red and blue are (name, ESPN id)."""
    who = lambda k, o: {"id": k[1], "order": o, "athlete": {"displayName": k[0]}}
    return {"id": "ev" + cid, "name": "UFC " + cid, "date": start, "status": {"type": {}},
            "competitions": [{"id": cid, "competitors": [who(red, 1), who(blue, 2)], "status": {"type": {}},
                              "type": {"abbreviation": "Lightweight"}}]}


def test_debutants_bring_their_profile_but_not_a_namesakes(raw_dir, monkeypatch):
    tott = pd.read_csv(raw_dir / "raw" / "ufc_fighter_tott.csv")
    tott.loc[len(tott)] = tott.iloc[0].to_dict() | {"FIGHTER": "New Guy", "URL": "x/newguy", "DOB": "Jan 01, 2000"}
    tott.to_csv(raw_dir / "raw" / "ufc_fighter_tott.csv", index=False)
    (raw_dir / "espn").mkdir()
    (raw_dir / "espn" / "athletes.csv").write_text("espn_id,fighter_id\n1,al\n2,bo\n")
    monkeypatch.setattr(model, "train", _flat_model)
    st = store.build(raw_dir, download=False)
    cards, new, lines = export.cards(st, [_event("7", ("Al Ape", "1"), ("New Guy", "50")),
                                          _event("8", ("Al Ape", "1"), ("Bo Bat", "51"))])
    assert set(new) == {"e50", "e51"}  # the second Bo Bat is not the one who already fought in the UFC
    assert str(st.bios["e50"]["dob"].date()) == "2000-01-01" and "dob" not in st.bios["e51"]
    assert cards[0]["fights"][0]["b_id"] == "e50"


def test_a_prediction_against_a_replaced_opponent_is_not_scored(tmp_path):
    """Red still won, but against someone else. Scoring only the replacement's wins as void would favor the model."""
    ev = _event("1", ("R", "10"), ("Late", "99"))
    ev["competitions"][0]["status"]["type"]["completed"] = True
    ev["competitions"][0]["competitors"][0]["winner"] = True
    ledger.add_predictions([_line()], DAY("2030-01-08", tz="UTC"), tmp_path)
    ledger.add_results(upcoming.results([ev]), tmp_path)
    d = ledger.scored(tmp_path)
    assert not d.done[0] and pd.isna(d.red_won[0])


def test_the_ledger_closes_at_the_first_fight_not_the_main_card():
    """ESPN gave UFC 287 the time of its main card, four hours after the first fight."""
    ev = _event("1", ("R", "10"), ("B", "20"), "2023-04-09T02:00Z")
    ev["competitions"][0]["date"] = "2023-04-09T02:00Z"
    ev["competitions"].insert(0, ev["competitions"][0] | {"id": "2", "date": "2023-04-08T22:00Z"})
    [card] = upcoming.cards([ev])
    assert (card["start"], card["date"]) == ("2023-04-08T22:00Z", "2023-04-08")


def test_a_later_start_time_does_not_reopen_a_card(tmp_path):
    """ESPN can correct the time of a card after its first fight. A card moved to another day is open again."""
    at = lambda s: DAY(s, tz="UTC")
    ledger.add_predictions([_line()], at("2030-01-09"), tmp_path)
    assert ledger.add_predictions([_line(starts="2030-01-11T02:00Z", v3=.9)], at("2030-01-10 23:30"), tmp_path) == 0
    assert ledger.add_predictions([_line(starts="2030-02-10T22:00Z", date="2030-02-10")], at("2030-01-10 23:30"), tmp_path) == 1


@pytest.mark.parametrize("status, lines", [({"state": "in"}, 0), ({"state": "post", "completed": True}, 0), ({"state": "pre"}, 2),
                                           ({"name": "STATUS_CANCELED", "state": "post", "completed": False}, 2)])
def test_a_card_with_a_fight_under_way_is_closed_whatever_time_is_listed(raw_dir, monkeypatch, status, lines):
    monkeypatch.setattr(model, "train", _flat_model)
    ev = _event("7", ("Al Ape", "1"), ("Bo Bat", "2"))
    ev["competitions"].insert(0, ev["competitions"][0] | {"id": "6", "status": {"type": status}})
    cards, _, got = export.cards(store.build(raw_dir, download=False), [ev])
    assert len(got) == lines and len(cards[0]["fights"]) == 2 and "started" not in cards[0]


def test_a_slow_clock_stops_the_update(monkeypatch):
    now, sent = DAY.now(tz="UTC"), lambda t: SimpleNamespace(status_code=200, headers={"Date": f"{t:%a, %d %b %Y %H:%M:%S} GMT"},
                                                             raise_for_status=lambda: None, json=lambda: {"ok": 1})
    monkeypatch.setattr(espn._session, "get", lambda *a, **k: sent(now - pd.Timedelta(hours=3)))
    assert espn.get("https://x") == {"ok": 1}  # a cached page
    monkeypatch.setattr(espn._session, "get", lambda *a, **k: sent(now + pd.Timedelta(hours=3)))
    with pytest.raises(ValueError, match="180 minutes slow"):
        espn.get("https://x")


def test_no_finished_fights_is_not_an_error(tmp_path):
    none = upcoming.confirm(upcoming.results([_event("1", ("R", "10"), ("B", "20"))]), pd.DataFrame({"date": [DAY("2030-01-01")]}),
                            pd.DataFrame(columns=["espn_id", "fighter_id"]))
    assert ledger.add_results(none, tmp_path) == 0


def test_a_missing_winner_waits_for_the_other_source():
    """ESPN still has no winner for a decision in February 2026, and a result can't be changed once it is saved."""
    done = pd.DataFrame([["1", "2030-01-10", None, "10", "20"], ["2", "2030-01-10", None, "11", "21"], ["3", "2030-01-10", None, "12", "22"],
                         ["4", "2030-01-10", "13", "13", "23"]], columns=["cid", "date", "winner", "x", "y"])
    athletes = pd.DataFrame({"espn_id": ["10", "20", "11", "21", "12", "22"], "fighter_id": ["r1", "b1", "r2", "b2", "r3", "b3"]})
    fights = pd.DataFrame([[DAY("2030-01-10"), "b1", "r1", "b1", "win"], [DAY("2030-01-11"), "r2", "b2", None, "draw"],
                           [DAY("2029-01-10"), "r3", "b3", "r3", "win"]],
                          columns=["date", "fighter_1_id", "fighter_2_id", "winner_id", "result"])
    got = upcoming.confirm(done, fights, athletes).set_index("cid").winner
    assert list(got.index) == ["1", "2", "4"]  # 3 has only an older meeting, so it is tried again next time
    assert got["1"] == "20" and pd.isna(got["2"]) and got["4"] == "13"


def test_an_interrupted_write_leaves_the_ledger_whole(tmp_path, monkeypatch):
    t = DAY("2030-01-08", tz="UTC")
    ledger.add_predictions([_line()], t, tmp_path)
    before = (tmp_path / "predictions.csv").read_bytes()
    monkeypatch.setattr(ledger.os, "replace", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        ledger.add_predictions([_line(cid="2")], t, tmp_path)
    assert (tmp_path / "predictions.csv").read_bytes() == before
    monkeypatch.undo()
    ledger.add_predictions([_line(cid="2")], t, tmp_path)
    assert (tmp_path / "predictions.csv").read_bytes().startswith(before) and len(ledger.read("predictions", tmp_path)) == 2


def test_a_card_that_already_happened_does_not_stop_the_update(raw_dir, monkeypatch):
    """ESPN can leave a card open after its fights, or one that was called off, are behind us."""
    monkeypatch.setattr(model, "train", _flat_model)
    st = store.build(raw_dir, download=False)
    cards, _, lines = export.cards(st, [_event("7", ("Al Ape", "1"), ("Bo Bat", "2"), "2020-03-01T22:00Z"),
                                        _event("8", ("Al Ape", "1"), ("Bo Bat", "2"))])
    assert [c["event"] for c in cards] == ["UFC 8"] and len(lines) == 1


def test_an_empty_feed_does_not_empty_the_app(raw_dir, monkeypatch):
    build = store.build
    monkeypatch.setattr(store, "DATA_DIR", raw_dir)
    monkeypatch.setattr(store, "build", lambda **k: build(raw_dir, **k))
    monkeypatch.setattr(espn, "scoreboard", lambda *a: [])
    monkeypatch.setattr(upcoming, "results", lambda *a: pytest.fail("went on without any cards"))
    with pytest.raises(ValueError, match="no UFC cards"):
        update.run(download=False)


def test_two_programs_cannot_update_at_once(tmp_path, monkeypatch):
    """A server that updates daily and someone running the command by hand would both add to the ledger."""
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    monkeypatch.setattr(store, "build", lambda **k: pytest.fail("ran during another update"))
    other = f"from ufcdata import store; store.DATA_DIR = store.Path({str(tmp_path)!r})\nwith store.only_one(): print('on', flush=True); input()"
    p = subprocess.Popen([sys.executable, "-c", other], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline() == "on\n"
        with pytest.raises(RuntimeError, match="Another update"):
            update.run()
    finally:
        p.kill()  # as in a crash
        p.wait()
    with store.only_one():
        pass


def test_a_cancelled_fight_does_not_widen_every_later_update(tmp_path, monkeypatch):
    starts = []
    monkeypatch.setattr(ledger, "LEDGER", tmp_path / "ledger")
    monkeypatch.setattr(espn, "scoreboard", lambda a, b: starts.append(a) or [])
    monkeypatch.setattr(ledger.read, "__defaults__", (tmp_path / "ledger",))
    pd.DataFrame([["1", "al"]], columns=["espn_id", "fighter_id"]).pipe(
        lambda a: espn.save(tmp_path / "espn", espn.load(tmp_path) | {"athletes": a}))
    ledger.add_predictions([_line(), _line(cid="2")], DAY("2030-01-08", tz="UTC"), tmp_path / "ledger")
    none = pd.DataFrame(columns=["date", "fighter_1", "fighter_2", "fighter_1_id", "fighter_2_id"])
    update.fetch_espn(tmp_path, DAY("2031-01-10"), none)
    assert min(starts) == DAY("2030-01-10")  # nothing is known about that card yet, so go back for it
    ledger.add_results(pd.DataFrame([["1", "2030-01-10", "10"]], columns=["cid", "date", "winner"]), tmp_path / "ledger")
    starts.clear()
    update.fetch_espn(tmp_path, DAY("2031-01-10"), none)
    assert min(starts) == DAY("2031-01-10") - pd.Timedelta(days=update.BACK)  # fight 2 was called off


def test_outside_cards_are_read_again_until_they_have_results(monkeypatch):
    read, today = [], pd.Timestamp.today().normalize()
    bouts = pd.DataFrame([["1", "old", "lfa", today - pd.Timedelta(days=400), "1", "3", .5],
                          ["2", "new", "lfa", today - pd.Timedelta(days=9), "1", "4", .5],
                          ["3", "done", "lfa", today - pd.Timedelta(days=9), "1", "5", 1.]], columns=espn.BOUTS)
    t = {"athletes": pd.DataFrame(columns=["espn_id", "fighter_id"]), "bouts": bouts}
    monkeypatch.setattr(espn, "_log", lambda a: ["lfa/events/old", "lfa/events/new", "lfa/events/done"])
    monkeypatch.setattr(espn, "_card", lambda r: read.append(r) or [["2", "new", "lfa", today, "1", "4", 1.]])
    espn.update_careers(t, [_event("9", ("A", "1"), ("B", "2"))], pd.DataFrame(columns=["fighter_1", "fighter_2", "fighter_1_id", "fighter_2_id"]))
    assert read == ["lfa/events/new"] and t["bouts"].set_index("cid").x_win["2"] == 1


def test_a_new_profile_replaces_the_placeholder_id(monkeypatch):
    """The source adds some profiles weeks after the fight, which changes that fighter's id."""
    monkeypatch.setattr(espn, "_log", lambda a: [])
    t = {"athletes": pd.DataFrame([["1", "unlisted-newguy"], ["2", "bo"]], columns=["espn_id", "fighter_id"]),
         "bouts": pd.DataFrame(columns=espn.BOUTS)}
    past = pd.DataFrame([[DAY("2029-01-01"), "New Guy", "abc123", "Bo Bat", "bo"]],
                        columns=["date", "fighter_1", "fighter_1_id", "fighter_2", "fighter_2_id"])
    espn.update_careers(t, [_event("9", ("New Guy", "1"), ("Bo Bat", "2"))], past)
    assert t["athletes"].set_index("espn_id").fighter_id.to_dict() == {"1": "abc123", "2": "bo"}


def test_a_second_spelling_is_reported(monkeypatch, capsys):
    """Matthieu Duclos was listed as Matthieu Letho-Duclos in a second fight, and became a new fighter without a history."""
    monkeypatch.setattr(espn, "_log", lambda a: [])
    t = {"athletes": pd.DataFrame([["1", "abc123"], ["2", "bo"]], columns=["espn_id", "fighter_id"]), "bouts": pd.DataFrame(columns=espn.BOUTS)}
    past = pd.DataFrame([[DAY("2030-01-10"), "New-Guy", "unlisted-newguy", "Bo Bat", "bo"]],
                        columns=["date", "fighter_1", "fighter_1_id", "fighter_2", "fighter_2_id"])
    espn.update_careers(t, [_event("9", ("Newton Guy", "1"), ("Bo Bat", "2"))], past)
    said = capsys.readouterr().out
    assert "abc123" in said and "unlisted-newguy" in said and said.count("ESPN athlete") == 1


def test_comparison_without_any_shared_fights(tmp_path):
    (tmp_path / "other_apps.csv").write_text("app,date,event,a,b,pick,score\n")
    (tmp_path / "published.csv").write_text("app,since,right,total,as_of,source\n")
    past = pd.DataFrame(columns=["a_name", "b_name", "date", "a_win", "market_a_win", "target_a_win"])
    assert apps.compare(tmp_path, past)["same"]["n"] == 0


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


def test_a_broken_page_of_another_app_does_not_hold_up_the_server():
    start = time.perf_counter()
    for piece in ('<p class="text-base">', '<p class="text-base', '<div data-fight=""', "Model score "):
        assert apps.parse(piece * 15000).empty  # 300 KB took about 20 seconds
    assert time.perf_counter() - start < 5


def test_rounds_from_the_feed_are_a_number():
    who = lambda n, i: {"id": i, "order": int(i), "athlete": {"displayName": n}}
    c = lambda cid, n: {"id": cid, "competitors": [who("X", "1"), who("Y", "2")], "status": {"type": {}},
                        "format": {"regulation": {"periods": n}}}
    ev = {"id": "9", "name": "UFC 1", "date": "2030-01-11T03:00Z", "status": {"type": {}},
          "competitions": [c("1", "<img src=x onerror=alert(1)>"), c("2", 5), c("3", None)]}
    assert [f["rounds"] for f in upcoming.cards([ev])[0]["fights"]] == [3, 5, 3]
