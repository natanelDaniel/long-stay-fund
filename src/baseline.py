"""Baselines for adoption wait (AdoptionSpeed 0-4) with rescuer-grouped CV.

Usage: python -P -E baseline.py <train.csv>

Stages (each adds to the previous one):
  A  age + type only
  B  all listing fields a rescuer types in (no RescuerID-derived features)
  C  B + rescuer listing count (how many pets this rescuer has listed)
  D  C + description text (out-of-fold ridge score on TF-IDF)
Metrics: quadratic weighted kappa (QWK, the original competition metric) with class cut
points matched to the training-fold class shares, and AUC / Brier for the long-stay flag
(AdoptionSpeed == 4: not adopted within 100 days).
"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
df = pd.read_csv(sys.argv[1])
y = df.AdoptionSpeed.values
long_stay = (y == 4).astype(int)
groups = df.RescuerID.values

desc = df.Description.fillna("")
df["desc_words"] = desc.str.split().str.len()
df["has_name"] = df.Name.notna() & ~df.Name.fillna("").str.lower().str.contains("no name|unknown|not named")
df["pure_breed"] = ((df.Breed2 == 0) | (df.Breed2 == df.Breed1)) & (df.Breed1 != 307)
df["rescuer_count"] = df.groupby("RescuerID").PetID.transform("count")

LISTING = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
           "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State",
           "VideoAmt", "PhotoAmt", "desc_words", "has_name", "pure_breed"]
CATS = ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State", "Gender"]
STAGES = {
    "A age+type": ["Type", "Age"],
    "B listing fields": LISTING,
    "C + rescuer count": LISTING + ["rescuer_count"],
    "D + text": LISTING + ["rescuer_count", "text_score"],
}

folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, y, groups))

# Out-of-fold text score: a ridge regression on TF-IDF, fitted only on training folds.
text_oof = np.zeros(len(df))
for tr, va in folds:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)
    xtr = vec.fit_transform(desc.iloc[tr])
    ridge = Ridge(alpha=3.0).fit(xtr, y[tr])
    text_oof[va] = ridge.predict(vec.transform(desc.iloc[va]))
df["text_score"] = text_oof
# Note: stage D uses text_oof for training rows too, which is itself out-of-fold, so no row
# ever sees a text score fitted on its own label.


def cut_by_shares(train_pred, train_y, pred):
    """Turn a continuous score into classes 0-4 so class shares match the training fold."""
    shares = np.bincount(train_y, minlength=5).cumsum()[:-1] / len(train_y)
    cuts = np.quantile(train_pred, shares)
    return np.digitize(pred, cuts)


PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_child_samples=30,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=SEED)
BPARAMS = dict(PARAMS, objective="binary")

rows = []
for name, feats in STAGES.items():
    cats = [c for c in CATS if c in feats]
    oof_cls = np.zeros(len(df), dtype=int)
    oof_long = np.zeros(len(df))
    for tr, va in folds:
        X = df[feats].astype(float)
        dtr = lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=cats, free_raw_data=False)
        reg = lgb.train(PARAMS, dtr, num_boost_round=600)
        p_tr, p_va = reg.predict(X.iloc[tr]), reg.predict(X.iloc[va])
        oof_cls[va] = cut_by_shares(p_tr, y[tr], p_va)
        btr = lgb.Dataset(X.iloc[tr], long_stay[tr], categorical_feature=cats)
        clf = lgb.train(BPARAMS, btr, num_boost_round=400)
        oof_long[va] = clf.predict(X.iloc[va])
    qwk = cohen_kappa_score(y, oof_cls, weights="quadratic")
    fold_qwk = [cohen_kappa_score(y[va], oof_cls[va], weights="quadratic") for _, va in folds]
    rows.append((name, qwk, np.std(fold_qwk), roc_auc_score(long_stay, oof_long),
                 brier_score_loss(long_stay, oof_long)))

base_brier = brier_score_loss(long_stay, np.full(len(df), long_stay.mean()))
print(f"rows {len(df)}, rescuers {df.RescuerID.nunique()}, long-stay share {long_stay.mean():.3f}")
print(f"majority-class QWK 0.000; constant long-stay Brier {base_brier:.4f}")
print(f"{'stage':22s} {'QWK':>6s} {'±fold':>6s} {'AUC4':>6s} {'Brier4':>7s}")
for name, qwk, sd, auc, brier in rows:
    print(f"{name:22s} {qwk:6.3f} {sd:6.3f} {auc:6.3f} {brier:7.4f}")
