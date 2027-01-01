import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from ufcdata import export, store
from ufcdata.server import api, service
from ufcdata.server.api import app
from ufcdata.tracking import db, ledger

SOON = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=5)
CARD = {"event": "UFC 999", "date": str(SOON.date()), "start": SOON.isoformat(), "fights": [
    {"cid": "77", "a": "Bo Bat", "b": "Al Ant", "a_id": "bo", "b_id": "al", "limit": 155, "womens": False, "rounds": 5, "top": True,
     "weight_class": "Lightweight", "p": .5, "how": [0] * 6, "odds": {"book": "Book", "a": 1.5, "b": 2.8, "p": .65}}]}


@pytest.fixture
def client(raw_dir, tmp_path, monkeypatch):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "cards.json").write_text(json.dumps([CARD]))
    monkeypatch.setattr(service, "APP_DIR", tmp_path / "app")
    monkeypatch.setattr(store, "DATA_DIR", raw_dir)
    monkeypatch.setenv("UFC_DB", str(tmp_path / "ufc.db"))
    blank = pd.DataFrame(columns=ledger.COLUMNS)
    monkeypatch.setattr(ledger, "read", lambda *a, **k: blank)
    with TestClient(app) as c:
        yield c


def ask(client, **q):
    return client.post("/v1/predictions", json={"a": "al", "b": "bo", **q})


def fights(*rows):
    return pd.DataFrame([{"fight_id": f"r{i}", "date": pd.Timestamp(d), "fighter_1_id": "al", "fighter_2_id": "bo", "winner_id": w,
                          "method": "Decision"} for i, (d, w) in enumerate(rows)])


def test_answer_adds_up_and_is_saved_once(client):
    r = ask(client, app="t").json()
    assert r["a_win"] + r["b_win"] == pytest.approx(1)
    assert sum(sum(s.values()) for s in r["how"].values()) == pytest.approx(1, abs=.001)
    assert r["goes_to_decision"] == pytest.approx(r["how"]["a"]["Decision"] + r["how"]["b"]["Decision"], abs=.001)
    again = ask(client, app="t").json()
    assert r["new"] and not again["new"] and again["id"] == r["id"]
    assert ask(client, rounds=3, app="t").json()["id"] != r["id"]
    assert "id" not in ask(client, save=False).json()
    d = client.get("/v1/predictions").json()
    assert d["total"] == 2
    assert client.get(f"/v1/predictions/{r['id']}").json()["answer"]["how"] == r["how"]


def test_a_booked_fight_asked_by_name_is_the_same_fight(client):
    """Both have been away for years, but they are booked, so they are judged as of the card."""
    named, card = ask(client).json(), client.post("/v1/predictions", json={"cid": "77"}).json()
    assert (named["red"], named["rounds"], named["date"]) == ("b", 5, CARD["date"])
    assert named["a_win"] == pytest.approx(card["b_win"], abs=2e-4) and not any("has not fought" in n for n in named["notes"])
    assert ask(client, rounds=3).json()["rounds"] == 3


def test_card_fight_knows_its_corner_and_odds(client):
    r = client.post("/v1/predictions", json={"cid": "77"}).json()
    assert (r["a"]["id"], r["red"], r["rounds"], r["odds"]["a_win"]) == ("bo", "a", 5, .65)
    flipped = ask(client).json()
    assert flipped["odds"]["a_win"] == .35 and flipped["odds"]["a"] == 2.8
    assert client.get("/v1/predictions").json()["results"][0]["cid"] == "77"


def test_bad_requests_say_what_is_wrong(client):
    assert ask(client, b="al").status_code == 422
    assert ask(client, b="nobody").status_code == 404
    assert ask(client, b="Sam Name").status_code == 409
    assert ask(client, date="1990-01-01").status_code == 422
    assert client.post("/v1/predictions", json={"a": "al"}).status_code == 422
    assert client.post("/v1/predictions/batch", json={"fights": [{"a": "al", "b": "bo"}, {"a": "al", "b": "zz"}]}).status_code == 404
    assert client.get("/v1/predictions").json()["total"] == 0


def test_pick_can_change_until_the_card_starts(client):
    i = client.post("/v1/predictions", json={"cid": "77"}).json()["id"]
    assert client.post("/v1/picks", json={"prediction_id": i, "side": "a", "stake": 10}).status_code == 422
    client.post("/v1/picks", json={"prediction_id": i, "side": "a"})
    p = client.post("/v1/picks", json={"prediction_id": i, "side": "b", "stake": 10, "odds": 2.8}).json()["pick"]
    assert p["side"] == "b" and client.get("/v1/record").json()["picks"]["made"] == 1
    with db.connect() as c:
        c.execute("UPDATE predictions SET starts = '2020-01-01T00:00Z'")
    assert client.post("/v1/picks", json={"prediction_id": i, "side": "a"}).status_code == 409
    assert client.delete(f"/v1/picks/{i}").status_code == 409


def test_results_grade_predictions_and_picks(client):
    i = ask(client).json()["id"]
    client.post("/v1/picks", json={"prediction_id": i, "side": "a", "stake": 10, "odds": 2.5})
    with db.connect() as c:
        # An old meeting must not count, and the next one must
        assert db.settle(c, fights(("2020-01-15", "bo"))) == 0
        assert db.settle(c, fights(("2020-01-15", "bo"), (CARD["date"], "al"))) == 1
        assert db.settle(c, fights((CARD["date"], "bo"))) == 0  # never graded twice
    r = client.get("/v1/record").json()
    assert r["all"]["fights"] == 1 and r["picks"]["profit"] == 15 and r["picks"]["right"] == 1
    assert client.delete(f"/v1/predictions/{i}").status_code == 409


def test_asking_after_the_fight_never_counts(client):
    ask(client)
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    with db.connect() as c:
        c.execute("UPDATE predictions SET starts = NULL, cid = NULL, fight_date = NULL")
        db.settle(c, fights((today, "al")))
        assert c.execute("SELECT outcome FROM predictions").fetchone()[0] == "late"
    assert client.get("/v1/record").json()["all"]["fights"] == 0


def test_only_the_last_prediction_of_a_fight_counts(client):
    ask(client), ask(client, rounds=5)
    with db.connect() as c:
        db.settle(c, fights((CARD["date"], "al")))
        assert len(db.counted(c)) == 1


def test_database_survives_a_restart_and_a_failed_write(client):
    ask(client)
    with pytest.raises(RuntimeError), db.connect() as c:
        c.execute("DELETE FROM predictions")
        raise RuntimeError
    with db.connect() as c:
        assert c.execute("SELECT count(*) FROM predictions").fetchone()[0] == 1
        assert c.execute("SELECT count(*) FROM models").fetchone()[0] == 1


def test_fighter_page_and_failed_update(client, monkeypatch):
    ask(client)
    f = client.get("/v1/fighters/al").json()
    assert f["fights"][0]["rating_after"] == f["rating"] and len(f["predictions"]) == 1 and f["saved_ratings"]
    from ufcdata import update
    monkeypatch.setattr(update, "run", lambda **k: 1 / 0)
    service.run_update(app)
    h = client.get("/v1/health").json()
    assert h["update"]["state"] == "failed" and ask(client).status_code == 200


def test_key_locks_everything_but_the_page(client, monkeypatch):
    monkeypatch.setattr(api, "KEY", "secret")
    assert client.get("/").status_code == client.get("/v1/health").status_code == 200
    assert client.get("/v1/record").status_code == client.get("/fights").status_code == 401
    assert client.get("/v1/record", headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/v1/record", headers={"Authorization": "Bearer secret"}).status_code == 200


def saved(made, a="al", b="bo", starts=None, day=None, known="2020-03-01", **more):
    """A row as it would have been saved at that moment, by a model that knew results through `known`."""
    with db.connect() as c:
        c.execute("INSERT OR IGNORE INTO models VALUES (?, ?, ?, 1, '{}')", (known, known, known))
        i = db.new_id()
        db.insert(c, "predictions", {"id": i, "made_at": made, "source": "asked", "a_id": a, "b_id": b, "a": a, "b": b, "a_win": .6,
                                     "starts": starts, "fight_date": day, "model_id": known, **more})
    return i


def outcomes(*rows, ids={}):
    with db.connect() as c:
        db.settle(c, fights(*rows), ids)
        return [r[0] for r in c.execute("SELECT outcome FROM predictions ORDER BY rowid")]


def test_asking_days_after_a_fight_the_data_missed_is_late(client):
    saved("2024-05-07T15:00:00+00:00", known="2024-04-27")  # fought Saturday the 4th, results not loaded yet
    saved("2024-05-07T15:00:00+00:00", known="2024-04-27", day="2024-05-04")
    assert outcomes(("2024-05-04", "al"), ("2024-11-02", "al")) == ["late", "late"]


def test_asking_about_a_rematch_the_day_after_is_graded(client):
    saved("2024-05-05T15:00:00+00:00", known="2024-05-04")  # already knew how the 4th went
    assert outcomes(("2024-05-04", "al")) == [None]
    assert outcomes(("2024-05-04", "al"), ("2024-11-02", "bo")) == ["b"]


def test_a_card_that_moves_is_graded_on_its_new_day(client):
    booked = {"starts": "2024-05-04T22:00Z", "day": "2024-05-04"}
    saved("2024-05-01T15:00:00+00:00", **booked)
    assert outcomes(("2024-06-15", "bo")) == ["b"]


def test_a_card_moved_up_does_not_let_a_known_result_count(client):
    booked = {"starts": "2024-05-04T22:00Z", "day": "2024-05-04"}
    saved("2024-05-04T12:00:00+00:00", **booked)  # Saturday morning, but it was fought on Friday
    saved("2024-05-02T12:00:00+00:00", **booked)
    assert outcomes(("2024-05-03", "bo")) == ["late", "b"]


def test_a_debut_is_graded_once_the_fighter_has_an_id(client):
    saved("2024-05-01T15:00:00+00:00", a="e55", starts="2024-05-04T22:00Z", day="2024-05-04")
    assert outcomes(("2024-05-04", "al")) == [None]
    assert outcomes(("2024-05-04", "al"), ids={"55": "al"}) == ["a"]


def test_us_evening_is_still_fight_day(client):
    saved("2024-05-05T03:00:00+00:00")  # 11 pm on the 4th in New York
    saved("2024-05-04T03:00:00+00:00")  # 11 pm on the 3rd
    assert outcomes(("2024-05-04", "al")) == ["late", "a"]


def test_draws_and_swapped_corners(client):
    saved("2024-05-01T15:00:00+00:00"), saved("2024-05-01T15:00:00+00:00", a="bo", b="al")
    assert outcomes(("2024-05-04", "al")) == ["a", "b"]
    saved("2024-06-01T15:00:00+00:00", known="2024-05-04")
    assert outcomes(("2024-05-04", "al"), ("2024-07-04", None))[-1] == "none"
    assert client.get("/v1/record").json()["all"]["fights"] == 1


def test_picks_made_after_the_fight_do_not_count(client):
    i, j = saved("2024-05-01T15:00:00+00:00"), saved("2024-05-01T16:00:00+00:00")
    for x in (i, j):
        assert client.post("/v1/picks", json={"prediction_id": x, "side": "a", "stake": 10, "odds": 2}).status_code == 200
    with db.connect() as c:
        c.execute("UPDATE picks SET made_at = '2024-05-02T00:00:00+00:00' WHERE prediction_id = ?", (i,))
    outcomes(("2024-05-04", "al"))
    assert client.get(f"/v1/predictions/{i}").json()["pick"]["profit"] == 10
    late = client.get(f"/v1/predictions/{j}").json()["pick"]
    assert late["correct"] is None and late["profit"] is None
    k = client.get("/v1/record").json()["picks"]
    assert (k["made"], k["graded"], k["right"], k["bets"], k["profit"]) == (2, 1, 1, 1, 10)


def test_a_fight_counts_once_for_picks_too(client):
    for hour, side in ((10, "b"), (11, "b"), (12, "a")):
        i = saved(f"2024-05-01T{hour}:00:00+00:00")
        client.post("/v1/picks", json={"prediction_id": i, "side": side})
        with db.connect() as c:
            c.execute("UPDATE picks SET made_at = ? WHERE prediction_id = ?", (f"2024-05-01T{hour}:00:00+00:00", i))
    outcomes(("2024-05-04", "al"))
    k = client.get("/v1/record").json()["picks"]
    assert (k["graded"], k["right"], k["model_right"]) == (1, 1, 1)


def test_moved_card_moves_the_lock_and_saves_again(client):
    first = client.post("/v1/predictions", json={"cid": "77"}).json()["id"]
    card, f = app.state.live.by_cid["77"]
    later = SOON + pd.Timedelta(days=9)
    app.state.live.by_cid["77"] = ({**card, "date": str(later.date()), "start": later.isoformat()}, f)
    with db.connect() as c:
        c.execute("UPDATE predictions SET starts = '2020-01-01T00:00Z', made_at = '2019-12-01T00:00:00+00:00'")
    assert client.post("/v1/picks", json={"prediction_id": first, "side": "a"}).status_code == 409
    saved("2019-12-02T00:00:00+00:00", source="card", cid="77", starts=later.isoformat())
    assert client.post("/v1/picks", json={"prediction_id": first, "side": "a"}).status_code == 200  # it was put off, so it is open
    r = client.post("/v1/predictions", json={"cid": "77"}).json()
    assert r["new"] and client.get(f"/v1/predictions/{r['id']}").json()["starts"] == later.isoformat()


def test_a_started_fight_cannot_be_deleted_but_a_called_off_one_can(client):
    past = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=3)
    started = saved((past - pd.Timedelta(days=1)).isoformat(), starts=past.isoformat(), day=str(past.date()))
    called_off = saved("2020-01-01T00:00:00+00:00", starts="2020-01-15T22:00Z", day="2020-01-15")  # results go through March 2020
    assert client.delete(f"/v1/predictions/{started}").status_code == 409
    assert client.delete(f"/v1/predictions/{called_off}").status_code == 204


def test_yesterdays_card_is_not_a_booking(client):
    card, f = app.state.live.by_cid["77"]
    app.state.live.by_cid["77"] = ({**card, "date": "2026-01-01", "start": "2026-01-01T22:00Z"}, f)
    assert client.post("/v1/predictions", json={"cid": "77"}).status_code == 404
    i = ask(client).json()["id"]
    assert client.get(f"/v1/predictions/{i}").json()["starts"] is None


def test_strange_values_get_a_useful_answer(client):
    def send(path, body):
        r = client.post(path, content=body, headers={"Content-Type": "application/json"})
        assert r.status_code == 422 and r.json()["detail"][0]["msg"], body
        return r
    for bad in ('"rounds": NaN', '"rounds": 1e999', '"app": "\\ud800"', '"\\ud800": 1'):
        send("/v1/predictions", '{"a": "al", "b": "bo", %s}' % bad)
    i = ask(client).json()["id"]
    for bad in ('"stake": NaN, "odds": 2', '"stake": 5, "odds": 1e999', '"note": "\\ud800"'):
        send("/v1/picks", '{"prediction_id": "%s", "side": "a", %s}' % (i, bad))
    assert len(send("/v1/predictions", '{"a": "%s", "b": "bo"}' % ("x" * 100000)).content) < 500  # does not send it all back
    assert client.get(f"/v1/predictions?offset={10 ** 30}").status_code == 422


def test_letters_that_are_not_accents(client):
    L = app.state.live
    L.names["janblachowicz"] = ["al"]
    assert L.find("Jan Błachowicz") == "al"
    assert client.post("/v1/predictions", json={"a": "  ", "b": "bo"}).json()["detail"]["did_you_mean"] == []


def test_other_websites_cannot_change_anything(client, monkeypatch):
    ran = []
    monkeypatch.setattr(service, "start_update", lambda a: ran.append(1) or True)
    for sent in ({"Origin": "https://evil.com"}, {"Origin": "null"}):
        assert client.post("/v1/update", headers=sent).status_code == 403
        assert client.post("/refresh", headers=sent).status_code == 403
    assert not ran
    assert client.post("/v1/update", headers={"Origin": "http://testserver"}).status_code == 202
    assert client.post("/v1/update").status_code == 202


def test_refresh_waits_for_an_update(client, monkeypatch):
    monkeypatch.setattr(store, "build", lambda *a, **k: pytest.fail("ran during an update"))
    with service._updating:
        assert client.post("/refresh").status_code == 409
        assert client.post("/v1/update").status_code == 409


def test_many_can_open_a_new_database_at_once(tmp_path, monkeypatch):
    def count(_):
        with db.connect() as c:
            return c.execute("SELECT count(*) FROM picks").fetchone()[0]
    for k in range(20):
        monkeypatch.setenv("UFC_DB", str(tmp_path / f"{k}.db"))
        with ThreadPoolExecutor(12) as ex:
            assert list(ex.map(count, range(12))) == [0] * 12


def test_the_saved_answer_is_the_whole_answer(client):
    r = ask(client).json()
    kept = client.get(f"/v1/predictions/{r['id']}").json()["answer"]
    assert r["event"] == "UFC 999" and kept == {k: v for k, v in r.items() if k not in ("id", "new")}


def test_fighter_page_shows_predictions_from_before_their_debut(client):
    saved("2024-05-01T15:00:00+00:00", a="e55", b="bo")
    athletes = pd.DataFrame({"espn_id": ["55", "56"], "fighter_id": ["al", None]})
    app.state.store.espn = {"athletes": athletes}
    app.state.live = service.Live(app.state.store)
    assert len(client.get("/v1/fighters/al").json()["predictions"]) == 1


def test_an_interrupted_write_keeps_the_old_app_file(tmp_path):
    export._lines(tmp_path / "cards.json", [1])
    with pytest.raises(ValueError):
        export._lines(tmp_path / "cards.json", [float("nan")])
    with pytest.raises(UnicodeEncodeError):
        export._lines(tmp_path / "cards.json", ["x" * 100000, "\ud800"])
    assert json.loads((tmp_path / "cards.json").read_text()) == [1]


def test_host_header_cannot_pass_for_an_open_page(monkeypatch):
    monkeypatch.setattr(api, "KEY", "secret")

    class Fooled(Request):
        url = SimpleNamespace(path="/web//v1/record")  # what older versions of Starlette make of "Host: x/web/"

    async def inside(r):
        return "let in"
    r = Fooled({"type": "http", "method": "GET", "path": "/v1/record", "query_string": b"", "headers": [(b"host", b"x/web/")]})
    assert asyncio.run(api.check_key(r, inside)).status_code == 401


def test_a_negative_schedule_does_not_run_nonstop(raw_dir, monkeypatch):
    monkeypatch.setattr(service, "schedule", lambda *a: pytest.fail("scheduled"))
    monkeypatch.setattr(store, "DATA_DIR", raw_dir)
    monkeypatch.setenv("UFC_DB", str(raw_dir / "ufc.db"))
    monkeypatch.setenv("UFC_UPDATE_HOURS", "-1")
    with TestClient(app) as c:
        assert c.get("/v1/health").status_code == 200


def test_another_date_or_corner_is_not_the_booked_fight(client):
    """Only a question about the fight as it is booked may stand for it in the record."""
    real = ask(client).json()
    far = ask(client, date=str((SOON + pd.Timedelta(days=900)).date())).json()
    assert far["event"] is None and "odds" not in far
    assert ask(client, date=CARD["date"]).json()["event"] == CARD["event"]
    assert ask(client, red="b").json()["event"] == CARD["event"]  # the corner he has
    swapped = ask(client, red="a").json()
    with db.connect() as c:
        rows = {r["id"]: r for r in c.execute("SELECT * FROM predictions")}
        assert rows[far["id"]]["cid"] is None and rows[far["id"]]["market"] is None
        c.execute("DELETE FROM predictions WHERE id NOT IN (?, ?, ?)", (real["id"], far["id"], swapped["id"]))
        db.settle(c, fights((CARD["date"], "al")))
        assert list(db.counted(c).id) == [real["id"]]


def test_a_question_about_a_later_day_does_not_count_for_an_earlier_fight(client):
    for i, day in enumerate(("2024-05-04", "2024-05-05", "2026-01-01")):
        saved(f"2024-05-0{i + 1}T12:00:00+00:00", day=day, app=day, options=json.dumps({"date": day}))
    with db.connect() as c:
        db.settle(c, fights(("2024-05-04", "al")))
        assert list(db.counted(c).app) == ["2024-05-05"]


def test_the_key_page_is_not_shared_with_scripts_from_elsewhere(client, monkeypatch):
    assert client.get("/docs").status_code == 200
    assert "script-src 'self';" in client.get("/").headers["content-security-policy"]
    monkeypatch.setattr(api, "KEY", "secret")
    assert {client.get(p, headers={"X-API-Key": "secret"}).status_code for p in api.DOCS} == {404}


def test_a_failed_update_does_not_publish_the_error(client, monkeypatch):
    monkeypatch.setattr(app.state, "update", {"state": "failed", "why": "OSError: /home/me/data"}, raising=False)
    assert "/home/me" in client.get("/v1/health").json()["update"]["why"]
    monkeypatch.setenv("UFC_API_KEY", "secret")
    assert "/home/me" not in client.get("/v1/health").text


def test_a_large_request_is_refused(client):
    assert client.post("/v1/predictions", content=b"x" * (api.LARGEST + 1)).status_code == 413
    pieces = (b" " * 100_000 for _ in range(20))  # sent in pieces, without a length
    assert client.post("/v1/predictions", content=pieces, headers={"Content-Type": "application/json"}).status_code == 413
