"""Win probabilities with XGBoost on the R_/B_ table.

    python examples/xgb_red_blue.py
"""
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from xgboost import XGBClassifier

df = pd.read_parquet("data/processed/red_blue.parquet")
df = df[(df.Winner != "Draw") & (df.date >= "2002-01-01")].sort_values("date")
y = (df.Winner == "Red").astype(int)
# Weight_lbs is a fighter's latest weight, not fight-night weight, so it hints at the future.
X = df.drop(columns=["Winner", "date", "R_fighter", "B_fighter", "Referee", "location",
                     "R_Weight_lbs", "B_Weight_lbs"])
for c in ["R_Stance", "B_Stance", "weight_class"]:
    X[c] = X[c].astype("category")

# Oldest -> newest: train, one year to pick the number of trees, two years to score.
test_from = df.date.max() - pd.DateOffset(years=2)
valid_from = test_from - pd.DateOffset(years=1)
train, valid, test = df.date < valid_from, df.date.between(valid_from, test_from, "left"), df.date >= test_from

model = XGBClassifier(n_estimators=2000, learning_rate=0.02, max_depth=3, min_child_weight=10,
                      subsample=0.7, colsample_bytree=0.4, reg_lambda=5, enable_categorical=True,
                      early_stopping_rounds=100, eval_metric="logloss", random_state=0)
model.fit(X[train], y[train], eval_set=[(X[valid], y[valid])], verbose=False)
p = model.predict_proba(X[test])[:, 1]

print(f"train {train.sum()}, validate {valid.sum()}, test {test.sum()} (from {test_from.date()})")
base = y[train & (df.date >= "2010-03-21")].mean()
print(f"always Red  accuracy {y[test].mean():.3f}  log loss {log_loss(y[test], [base] * test.sum()):.3f}")
print(f"XGBoost     accuracy {accuracy_score(y[test], p > .5):.3f}  log loss {log_loss(y[test], p):.3f}"
      f"  Brier {brier_score_loss(y[test], p):.3f}")

print("\nCalibration: when it says X%, how often does Red win?")
cal = pd.DataFrame({"predicted": p, "actual": y[test]})
print(cal.groupby(pd.cut(cal.predicted, [0, .35, .45, .55, .65, 1]), observed=True)
      .agg(predicted=("predicted", "mean"), actual=("actual", "mean"), fights=("actual", "size")).round(3))
print("\nTop features")
print(pd.Series(model.feature_importances_, X.columns).nlargest(10).round(3).to_string())
