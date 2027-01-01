import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ufcdata.modeling import model

APP = Path(__file__).parent.parent / "app"
DATA = Path(__file__).parent.parent / "data/processed/model_fights.parquet"


@pytest.fixture(scope="module")
def table():
    """The real table if it was built. Otherwise random fights with the same columns, so that CI runs these tests too."""
    if DATA.exists():
        return pd.read_parquet(DATA)
    rng, n = np.random.default_rng(0), 600
    shared = [f for f in model.FEATURES if f not in model.CORNER]
    sides = {f"{s}_{f}": rng.normal(size=n) for s in "ab" for f in dict.fromkeys(shared + model.METHOD_SIDE)}
    df = pd.DataFrame(sides | {f"diff_{f}": sides[f"a_{f}"] - sides[f"b_{f}"] for f in shared}
                      | {f: rng.choice([-1.0, 0.0, 1.0], n) for f in model.CORNER})
    df["date"] = pd.date_range("2018-01-01", "2024-12-31", periods=n).normalize()
    df["weight_limit_lbs"], df["is_womens"] = rng.choice([135.0, 155.0, 185.0], n), rng.random(n) < .2
    df["scheduled_rounds"] = rng.choice([3, 5], n)
    df["target_a_win"] = (df.diff_rating + rng.normal(size=n) > 0).astype(int)
    df["target_method"] = rng.choice(model.METHODS, n)
    return df


needs_data = pytest.mark.skipif(not DATA.exists(), reason="run python -m ufcdata build first")


def test_swapping_fighters_flips_the_answer(table):
    df = table
    m, x = model.train(df), df.tail(300)
    flip = x.rename(columns=lambda c: "b" + c[1:] if c[:2] == "a_" else "a" + c[1:] if c[:2] == "b_" else c)
    diffs = [c for c in flip if c.startswith("diff_")]
    diffs += model.CORNER
    flip[diffs] = -flip[diffs]
    p, q = model.predict(m, x), model.predict(m, flip)
    np.testing.assert_allclose(p.a_win, q.b_win)
    for k in model.METHODS:
        np.testing.assert_allclose(p[f"a_{k}"], q[f"b_{k}"])
    sides = p[[f"{s}_{k}" for s in "ab" for k in model.METHODS]]
    np.testing.assert_allclose(sides.sum(axis=1), 1)
    np.testing.assert_allclose(p[[f"a_{k}" for k in model.METHODS]].sum(axis=1), p.a_win)
    np.testing.assert_allclose(p.distance, q.distance)


def test_training_ignores_fights_after_the_cutoff(table):
    df, cut = table, pd.Timestamp("2022-01-01")
    assert model.train(df, cut)["coef"] == model.train(df[df.date < cut], cut)["coef"]


@pytest.mark.skipif(not (APP / "cards.json").exists() or not shutil.which("node"),
                    reason="needs node and python -m ufcdata update")
def test_browser_model_matches_python():
    """cards.json holds Python's numbers; the app must get the same ones."""
    js = """
      const {predict,toDay}=require(process.argv[1]+'/predict.js');
      const j=f=>JSON.parse(require('fs').readFileSync(process.argv[1]+'/'+f));
      const [m]=j('model.json'),F=Object.fromEntries(j('fighters.json').map(f=>[f.id,f]));let n=0,worst=0;
      for(const c of j('cards.json'))for(const f of c.fights){const d=toDay(c.date);
        const r=predict(m,F[f.a_id],F[f.b_id],{dayA:d,dayB:d,limit:f.limit,womens:f.womens,rounds:f.rounds,red:1,top:f.top});
        n++;worst=Math.max(worst,Math.abs(r.p-f.p),...r.how.map((v,i)=>Math.abs(v-f.how[i])),Math.abs(r.distance-f.how[2]-f.how[5]));}
      console.log(JSON.stringify({n,worst}))"""
    out = json.loads(subprocess.run(["node", "-e", js, str(APP)], capture_output=True, text=True,
                                    check=True).stdout)
    assert out["n"] > 0 and out["worst"] < 0.002


@needs_data
def test_predict_endpoint(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from ufcdata import store
    from ufcdata.server.api import app
    monkeypatch.setattr(store, "DATA_DIR", DATA.parent.parent)
    monkeypatch.setenv("UFC_DB", str(tmp_path / "ufc.db"))  # not your own database
    q = {"a": "Jon Jones", "b": "Stipe Miocic", "weight_class": "Heavyweight", "rounds": 5}
    with TestClient(app) as c:
        r = c.get("/predict", params=q)
        assert r.status_code == 200, r.text
        assert abs(r.json()["a_win"] + r.json()["b_win"] - 1) < 1e-3
        assert c.get("/predict", params=q | {"b": "Jon Jones"}).status_code == 422
