"""Logistic regression on the diff_ columns of model_fights.

    python examples/baseline.py
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("data/processed/model_fights.parquet")
df = df[df.date >= "2010-01-01"]
X = [c for c in df.columns if c.startswith("diff_")]
split = df.date.max() - pd.DateOffset(years=2)
train, test = df[df.date < split], df[df.date >= split]

# No intercept: swapping A and B should exactly flip the prediction.
model = make_pipeline(SimpleImputer(strategy="constant", fill_value=0),
                      StandardScaler(with_mean=False),
                      LogisticRegression(fit_intercept=False, max_iter=2000))
model.fit(train[X], train.target_a_win)
p = model.predict_proba(test[X])[:, 1]
y = test.target_a_win

print(f"train {len(train)} fights before {split.date()}, test {len(test)} after")
print(f"always pick A   accuracy {y.mean():.3f}")
print(f"higher Elo      accuracy {((test.diff_elo > 0) == y).mean():.3f}")
print(f"logistic        accuracy {accuracy_score(y, p > .5):.3f}  log loss {log_loss(y, p):.3f} (coin flip 0.693)")
