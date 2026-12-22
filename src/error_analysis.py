"""Calibration and per-group quality of the out-of-fold predictions.
Usage: python -P -E error_analysis.py <train.csv> <oof.csv>"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

df = pd.read_csv(sys.argv[1]).merge(pd.read_csv(sys.argv[2]), on="PetID")
df["long"] = (df.y == 4).astype(int)
df["rescuer_count"] = df.groupby("RescuerID_x").PetID.transform("count")
bins = pd.cut(df.p_long, [0, .1, .2, .3, .4, .5, .6, .7, 1])
cal = df.groupby(bins, observed=True).agg(n=("long", "size"), predicted=("p_long", "mean"), actual=("long", "mean"))
print("calibration of P(not adopted in 100 days):\n", cal.round(3).to_string())


def report(name, key):
    rows = []
    for g, d in df.groupby(key, observed=True):
        if len(d) < 200 or d.long.nunique() < 2:
            continue
        rows.append((str(g), len(d), cohen_kappa_score(d.y, d.oof_cls, weights="quadratic"), roc_auc_score(d.long, d.p_long), d.long.mean()))
    print(f"\nby {name}:")
    for g, n, q, a, s in rows:
        print(f"  {g:22s} n={n:5d}  QWK {q:.3f}  AUC4 {a:.3f}  long share {s:.2f}")


report("type (1 dog, 2 cat)", "Type")
report("age months", pd.cut(df.Age, [-1, 2, 6, 12, 36, 300]))
report("rescuer listings", pd.cut(df.rescuer_count, [0, 1, 5, 20, 100, 1000]))
report("photo count", pd.cut(df.PhotoAmt, [-1, 0, 1, 3, 6, 40]))
