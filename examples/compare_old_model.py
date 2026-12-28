"""Run the V.1 CatBoost model, V.2 and V.3 on the same fights.

    git clone https://github.com/noahruiz416/UFC-Fight-Prediction-Application-Model ../v1
    pip install catboost
    python -m ufcdata build
    python examples/compare_old_model.py ../v1
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ufcdata.modeling import model, redblue

DATA = Path("data/processed")
CUTOFF = pd.Timestamp("2022-07-31")  #V.1 was trained on fights up to 7/30/22

if len(sys.argv) != 2:
    sys.exit("usage: python examples/compare_old_model.py <path to the V.1 repo>")
with open(Path(sys.argv[1]) / "catBoost_final.pkl", "rb") as f:
    v1 = pickle.load(f)

names = ["fighters", "events", "fights", "fighter_fights", "model_fights"]
tables = {n: pd.read_parquet(DATA / f"{n}.parquet") for n in names}
fights = tables["fights"].set_index("fight_id")

#build() returns fights newest first, so this puts the ids in the same order
order = tables["fights"].sort_values(["date", "card_position"], ascending=[True, False])
rb = redblue.build(tables, fix_leaks=False)[0].assign(fight_id=order["fight_id"].to_numpy()[::-1])
rb = rb.set_index("fight_id")
rb = rb[(rb.date >= CUTOFF) & (rb.Winner != "Draw")]
red_id, blue_id = fights.loc[rb.index, "fighter_1_id"], fights.loc[rb.index, "fighter_2_id"]
y = (rb.Winner == "Red").to_numpy()

#V.1 counted draws and no contests as losses, so we do the same for its inputs
past = tables["fighter_fights"].sort_values("date")
not_won = (past.result != "win").astype(int)
past["losses"] = not_won.groupby(past.fighter_id).cumsum() - not_won
losses = past.set_index(["fight_id", "fighter_id"])["losses"].to_dict()
rb["R_losses"] = [losses[k] for k in zip(rb.index, red_id)]
rb["B_losses"] = [losses[k] for k in zip(rb.index, blue_id)]
p1 = v1.predict_proba(rb[v1.feature_names_].fillna(0))[:, 1]

#V.2 and V.3 retrained with the same cutoff
mf = tables["model_fights"].set_index("fight_id")
test = mf.loc[rb.index]
p2, p3 = (np.where(test.a_id == red_id, out.a_win, out.b_win) for out in
          (model.predict(model.train(mf, CUTOFF, spec), test) for spec in (model.V2, model.V3)))

print(f"{len(y)} fights, {rb.date.min().date()} to {rb.date.max().date()}")
print(f"always Red  accuracy {y.mean():.3f}")
for name, p in (("V.1", p1), ("V.2", p2), ("V.3", p3)):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    print(f"{name}         accuracy {((p > .5) == y).mean():.3f}  "
          f"log loss {-np.log(np.where(y, p, 1 - p)).mean():.3f}  picked Red {(p > .5).mean():.0%}")
