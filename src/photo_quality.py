"""Photo-quality heads on DINOv2 embeddings, trained on the Pawpularity photos.

Usage: python -P -E photo_quality.py <paw_train.csv> <paw_emb.npz> <adopt_emb.npz> <out_features.npz> <out_heads.json>

1. Cross-validated check (5 folds) of:
   - a ridge regression for the Pawpularity score (RMSE vs predicting the mean),
   - a logistic probe for each of the 12 hand-labelled photo flags (AUC).
2. Refit on all Pawpularity photos, score every adoption photo, save the scores as features.
3. Export the heads (standardiser + weights) as JSON so the browser can run them on the
   same embedding.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold

paw_csv, paw_npz, adopt_npz, out_npz, out_json = sys.argv[1:6]
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage",
         "Human", "Occlusion", "Info", "Blur"]

paw = pd.read_csv(paw_csv)
pe = np.load(paw_npz)
assert list(pe["ids"]) == paw.Id.astype(str).tolist()
X = pe["emb"][pe["found"]]
paw = paw[pe["found"]].reset_index(drop=True)
mu, sd = X.mean(0), X.std(0) + 1e-6
Xs = (X - mu) / sd
y = paw.Pawpularity.values.astype(float)

kf = KFold(5, shuffle=True, random_state=42)
oof = np.zeros(len(y))
for tr, va in kf.split(Xs):
    oof[va] = Ridge(alpha=3000.0).fit(Xs[tr], y[tr]).predict(Xs[va])
rmse = mean_squared_error(y, oof) ** 0.5
rmse0 = mean_squared_error(y, np.full(len(y), y.mean())) ** 0.5
print(f"Pawpularity: n={len(y)}  RMSE ridge {rmse:.2f} vs mean-only {rmse0:.2f}  corr {np.corrcoef(y, oof)[0,1]:.3f}")

print(f"{'flag':14s} {'share':>6s} {'AUC':>6s}")
flag_auc = {}
for f in FLAGS:
    t = paw[f].values
    p = np.zeros(len(t))
    for tr, va in kf.split(Xs):
        p[va] = LogisticRegression(C=0.01, max_iter=2000).fit(Xs[tr], t[tr]).predict_proba(Xs[va])[:, 1]
    flag_auc[f] = roc_auc_score(t, p)
    print(f"{f:14s} {t.mean():6.3f} {flag_auc[f]:6.3f}")

# Refit on all photos and export.
heads = {"mean": mu.tolist(), "std": sd.tolist(), "heads": {}}
ridge = Ridge(alpha=3000.0).fit(Xs, y)
heads["heads"]["pawpularity"] = {"type": "linear", "w": ridge.coef_.tolist(), "b": float(ridge.intercept_),
                                 "cv_rmse": rmse, "cv_rmse_mean_only": rmse0}
logits = {}
for f in FLAGS:
    lr = LogisticRegression(C=0.01, max_iter=2000).fit(Xs, paw[f].values)
    heads["heads"][f] = {"type": "logistic", "w": lr.coef_[0].tolist(), "b": float(lr.intercept_[0]),
                         "cv_auc": flag_auc[f], "share": float(paw[f].mean())}
    logits[f] = lr
with open(out_json, "w") as fh:
    json.dump(heads, fh)

ae = np.load(adopt_npz)
A = (ae["emb"] - mu) / sd
feats = {"ids": ae["ids"], "found": ae["found"], "paw_score": ridge.predict(A)}
for f in FLAGS:
    feats["p_" + f.lower().replace(" ", "_")] = logits[f].predict_proba(A)[:, 1]
np.savez_compressed(out_npz, **feats)
print(f"saved {out_npz} ({len(A)} adoption photos) and {out_json}")
