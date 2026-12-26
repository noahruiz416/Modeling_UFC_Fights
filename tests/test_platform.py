import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ufcdata import db, ledger, service, store
from ufcdata.api import app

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
    again = ask(client, app="t").json()
    assert r["new"] and not again["new"] and again["id"] == r["id"]
    assert ask(client, rounds=5, app="t").json()["id"] != r["id"]
    assert "id" not in ask(client, save=False).json()
    d = client.get("/v1/predictions").json()
    assert d["total"] == 2
    assert client.get(f"/v1/predictions/{r['id']}").json()["answer"]["how"] == r["how"]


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
    from ufcdata import api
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
