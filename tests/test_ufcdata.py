import io
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ufcdata import store
from ufcdata.collect import clean, source
from ufcdata.modeling import features, redblue
from ufcdata.server.api import app


def test_duplicates_from_renamed_events_are_dropped(built):
    tables, report, *_ = built
    assert report["duplicate_fights_dropped"] == 1
    assert sorted(tables["fights"].fight_id) == ["f1", "f2", "f3", "f4"]
    assert not tables["rounds"].duplicated(["fight_id", "round", "fighter_id"]).any()


def test_shared_names_resolve_by_weight_and_suffixes_match(built):
    f = built[0]["fights"].set_index("fight_id")
    assert f.loc["f3", "fighter_2_id"] == "sam185"
    assert f.loc["f2", "fighter_2_id"] == "sam125"
    assert f.loc["f1", "fighter_1_id"] == "al"


def test_shared_names_prefer_someone_of_fighting_age():
    """Jean Silva (145 lbs, born 1996) fought at 155 in 2024. The other one is 160 lbs and born in 1977."""
    people = pd.DataFrame({"fighter_id": ["old", "young"], "name": "Jean Silva", "listed_weight_lbs": [160.0, 145.0],
                           "dob": pd.to_datetime(["1977-10-08", "1996-12-27"])})
    resolve = clean._Resolver(people)
    assert resolve("Jean Silva", 155, pd.Timestamp("2024-07-13")) == "young"
    assert resolve("Jean Silva", 155, pd.Timestamp("2006-01-01")) == "old"
    assert resolve("Jean Silva", 155, pd.Timestamp("2060-01-01")) == "old"  # nobody fits: closest weight


@pytest.mark.parametrize("fmt,rnd,clock,expected", [
    ("3 Rnd (5-5-5)", 3, 300, 900), ("1 Rnd + OT (12-3)", 2, 60, 780), ("No Time Limit", 1, 95, 95)])
def test_duration(fmt, rnd, clock, expected):
    assert clean.duration_seconds(fmt, rnd, clock) == expected


@pytest.mark.parametrize("raw,wc,title,is_title", [
    ("UFC Women's Strawweight Title Bout", "Strawweight", "undisputed", True),
    ("UFC Interim Light Heavyweight Title Bout", "Light Heavyweight", "interim", True),
    ("Road to UFC 3 Flyweight Tournament TitleBout", "Flyweight", "tournament", False),
    ("Heavyweight Bout", "Heavyweight", None, False)])
def test_weight_class(raw, wc, title, is_title):
    got = clean.parse_weight_class(raw)
    assert (got["weight_class"], got["title_type"], got["is_title_fight"]) == (wc, title, is_title)


def test_judge_scores_are_oriented_to_the_winner(built):
    j = built[0]["judge_scores"]
    assert j[["winner_points", "loser_points"]].values.tolist() == [[29, 28], [28, 29], [30, 27]]


def test_untracked_control_time_is_null_not_zero(built):
    r = built[0]["rounds"].set_index(["fight_id", "round", "fighter_id"])
    assert pd.isna(r.loc[("f4", 1, "al"), "ctrl_seconds"])


def test_features_use_only_the_past(built):
    model = built[2].set_index("fight_id")
    assert "f2" not in model.index  # no contest has no label
    first = model.loc["f1"]
    assert first.a_ufc_fights == first.b_ufc_fights == 0 and pd.isna(first.a_sig_landed_per_min)
    f4 = model.loc["f4"]
    al = "a" if f4.a_id == "al" else "b"
    assert (f4[f"{al}_ufc_fights"], f4[f"{al}_ufc_wins"], f4[f"{al}_streak"]) == (2, 2, 2)
    # f1: 10 landed in 4:00; f3: 20 landed over 13:00
    assert f4[f"{al}_sig_landed_per_min"] == pytest.approx(30 / 17)


def test_label_follows_the_corner_swap(built):
    tables, _, model, *_ = built
    winners = tables["fights"].set_index("fight_id").winner_id
    for r in model.itertuples():
        assert (r.a_id if r.target_a_win else r.b_id) == winners[r.fight_id]


@pytest.fixture
def client(raw_dir, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", raw_dir)
    with TestClient(app) as c:
        yield c


def test_api(client):
    assert client.get("/status").json()["fights"] == 4
    assert client.get("/fights", params={"fighter": "bo bat"}).json()["total"] == 3
    assert client.get("/fights", params={"title_fight": True}).json()["total"] == 1
    assert len(client.get("/fights/f4").json()["rounds"]) == 6
    assert client.get("/fighters/Sam Name").status_code == 409  # ambiguous
    assert client.get("/fighters/sam185").json()["fights"][0]["result"] == "loss"
    assert client.get("/fighters/nobody").status_code == 404
    assert client.get("/datasets/fights").text.startswith("fight_id")
    assert client.get("/datasets/secrets").status_code == 422


def test_matchup_matches_training_columns(client):
    m = client.get("/matchup", params={"a": "al", "b": "bo", "date": "2020-06-01"}).json()
    cols = {c for c in client.app.state.store.tables["model_fights"] if c.startswith(("a_", "b_", "diff_"))}
    assert set(m["features"]) == cols - {"a_id", "a_name", "b_id", "b_name"}
    past = client.get("/matchup", params={"a": "al", "b": "bo", "date": "2020-01-15"})
    assert past.status_code == 422


def test_failed_refresh_keeps_serving(client, monkeypatch):
    def boom(*a):
        raise OSError("offline")
    monkeypatch.setattr(store.source, "download", boom)
    assert client.post("/refresh").status_code == 502
    assert client.get("/status").json()["fights"] == 4


@pytest.mark.parametrize("name, change, why", [
    ("ufc_fight_results", lambda d: d.head(2), "has 2 rows"),  # a page that stopped halfway
    ("ufc_fight_results", lambda d: d.assign(OUTCOME=None), "OUTCOME"),
    ("ufc_fight_stats", lambda d: d.drop(columns="KD"), "KD"),
])
def test_a_bad_download_leaves_the_saved_files_alone(raw_dir, monkeypatch, name, change, why):
    good = {f.name: f.read_bytes() for f in (raw_dir / "raw").glob("*.csv")}

    def get(self, url, **k):
        body = good[url.rsplit("/", 1)[1]]
        body = change(pd.read_csv(io.BytesIO(body), dtype=str)).to_csv(index=False).encode() if name in url else body
        return SimpleNamespace(content=body, raise_for_status=lambda: None)
    monkeypatch.setattr(source.requests.Session, "get", get)
    with pytest.raises(ValueError, match=why):
        source.download(raw_dir / "raw")
    assert good == {f.name: f.read_bytes() for f in (raw_dir / "raw").glob("*.csv")}


def test_one_sided_missing_bio_is_blanked_on_both_sides():
    day = pd.Timestamp("2020-01-01")
    a = features.snapshot(features.State(), {"reach_in": 70.0, "height_in": 70.0}, day)
    b = features.snapshot(features.State(), {"height_in": 71.0}, day)
    got = features.pair_features(a, b, "Orthodox", None)
    assert pd.isna(got["a_reach_in"]) and pd.isna(got["b_reach_in"])
    assert got["a_stance"] is None and got["diff_height_in"] == -1


def test_an_unknown_stance_is_not_orthodox():
    def pair(a, b):
        day = pd.Timestamp("2020-01-01")
        return features.pair_features(*(features.snapshot(features.State(), {"stance": s}, day) for s in (a, b)), a, b)
    assert pair("Southpaw", "Orthodox")["diff_southpaw"] == 1 and pair("Orthodox", "Orthodox")["diff_southpaw"] == 0
    for a, b in (("Southpaw", None), (None, "Southpaw"), (float("nan"), "Orthodox"), (None, None)):
        got = pair(a, b)
        assert all(pd.isna(got[f"{p}_southpaw"]) for p in ("a", "b", "diff")), (a, b)


def test_deduction_notes_are_stripped_from_judge_names():
    raw = "Point Deducted: Low Blows by PrangleyCecil Peoples"
    assert clean._judge_name(raw, ("Trevor Prangley", "Al Ape")) == "Cecil Peoples"
    raw = "Two Points Deducted: Illegal Strikes by Each FighterCecil Peoples"
    assert clean._judge_name(raw, ("Trevor Prangley", "Al Ape")) == "Cecil Peoples"


def test_red_blue_averages_and_counts(built):
    df, _ = redblue.build(built[0], fix_leaks=False)
    assert list(df.columns) == redblue.COLUMNS and len(df.columns) == 144
    f4 = df.iloc[0]  # newest first: Al Ape (red) v Bo Bat (blue)
    # Al's totals were 10 then 20 landed: 0.5 * 10 + 0.5 * 20
    assert (f4.R_avg_SIG_STR_landed, f4.R_wins, f4.R_current_win_streak) == (15, 2, 2)
    # Bo lost, then had a no contest: still one loss, no draws
    assert (f4.B_losses, f4.B_draw, f4.B_current_lose_streak, f4.Winner) == (1, 0, 1, "Blue")
    assert pd.isna(df.iloc[-1].R_avg_KD)  # debut


def test_red_blue_swaps_only_when_corners_are_unknown(built):
    tables = dict(built[0])
    pd.testing.assert_frame_equal(redblue.build(tables)[0], redblue.build(tables, False)[0])
    for t in ("fights", "fighter_fights"):
        tables[t] = tables[t].assign(date=tables[t].date - pd.DateOffset(years=15))
    old = redblue.build(tables)[0]
    wins = {frozenset(x): w for x, w in zip(zip(old.R_fighter, old.B_fighter), zip(old.Winner, old.R_fighter, old.B_fighter))}
    w, r, b = wins[frozenset(("Al Ape", "Sam Name"))]
    assert (r if w == "Red" else b) == "Al Ape"  # label moves with the corner


def test_red_blue_matchup_has_the_training_columns(client):
    q = {"red": "al", "blue": "bo", "weight_class": "Lightweight", "date": "2020-06-01"}
    row = client.get("/matchup/red_blue", params=q).json()
    assert list(row) == [c for c in redblue.COLUMNS if c != "Winner"]
    assert row["R_wins"] == 2 and row["R_losses"] == 1
    assert client.get("/matchup/red_blue", params=q | {"blue": "al"}).status_code == 422
