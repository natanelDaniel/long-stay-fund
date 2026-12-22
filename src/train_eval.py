"""Adoption-wait model with rescuer-grouped CV: tabular + text + photo features.

Usage: python -P -E train_eval.py <train.csv> <adopt_dino.npz> <adopt_photo.npz> <out_dir>

Stages (each adds to the previous one):
  B  listing fields a rescuer types in
  C  + rescuer listing count
  D  + description text (out-of-fold ridge score on TF-IDF)
  E  + photo embedding (out-of-fold ridge score on DINOv2 embedding of the first photo)
  F  + photo-quality heads trained on Pawpularity (appeal score + 12 photo flags)
Metrics: QWK (class cut points matched to training-fold class shares), AUC / Brier for the
long-stay flag (AdoptionSpeed == 4). Saves out-of-fold predictions for error analysis.
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

train_csv, dino_npz, photo_npz, out_dir = sys.argv[1:5]
os.makedirs(out_dir, exist_ok=True)
SEED = 42
df = pd.read_csv(train_csv)
y = df.AdoptionSpeed.values
long_stay = (y == 4).astype(int)

desc = df.Description.fillna("")
df["desc_words"] = desc.str.split().str.len()
df["has_name"] = df.Name.notna() & ~df.Name.fillna("").str.lower().str.contains("no name|unknown|not named")
df["pure_breed"] = ((df.Breed2 == 0) | (df.Breed2 == df.Breed1)) & (df.Breed1 != 307)
df["rescuer_count"] = df.groupby("RescuerID").PetID.transform("count")

dino = np.load(dino_npz)
assert list(dino["ids"]) == df.PetID.astype(str).tolist()
E = dino["emb"]
E = (E - E.mean(0)) / (E.std(0) + 1e-6)
df["photo_found"] = dino["found"].astype(int)

photo = np.load(photo_npz)
assert list(photo["ids"]) == df.PetID.astype(str).tolist()
PHOTO_COLS = [k for k in photo.files if k not in ("ids", "found")]
for k in PHOTO_COLS:
    df[k] = np.where(photo["found"], photo[k], np.nan)

folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, y, df.RescuerID))

# Out-of-fold scores from high-dimensional inputs, fitted only on training folds.
df["text_score"] = 0.0
df["image_score"] = np.nan
has = dino["found"]
for tr, va in folds:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)
    ridge = Ridge(alpha=3.0).fit(vec.fit_transform(desc.iloc[tr]), y[tr])
    df.loc[df.index[va], "text_score"] = ridge.predict(vec.transform(desc.iloc[va]))
    tr_h, va_h = tr[has[tr]], va[has[va]]
    ridge_i = Ridge(alpha=1000.0).fit(E[tr_h], y[tr_h])
    df.loc[df.index[va_h], "image_score"] = ridge_i.predict(E[va_h])

LISTING = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
           "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State",
           "VideoAmt", "PhotoAmt", "desc_words", "has_name", "pure_breed"]
CATS = ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State", "Gender"]
STAGES = {
    "B listing fields": LISTING,
    "C + rescuer count": LISTING + ["rescuer_count"],
    "D + text": LISTING + ["rescuer_count", "text_score"],
    "E + photo embedding": LISTING + ["rescuer_count", "text_score", "image_score"],
    "F + photo quality": LISTING + ["rescuer_count", "text_score", "image_score"] + PHOTO_COLS,
}
PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_child_samples=30,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=SEED)
BPARAMS = dict(PARAMS, objective="binary")


def cut_by_shares(train_pred, train_y, pred):
    shares = np.bincount(train_y, minlength=5).cumsum()[:-1] / len(train_y)
    return np.digitize(pred, np.quantile(train_pred, shares))


results, last = [], None
for name, feats in STAGES.items():
    cats = [c for c in CATS if c in feats]
    X = df[feats].astype(float)
    oof_reg, oof_cls, oof_long = np.zeros(len(df)), np.zeros(len(df), dtype=int), np.zeros(len(df))
    gain = np.zeros(len(feats))
    for tr, va in folds:
        reg = lgb.train(PARAMS, lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=cats), num_boost_round=600)
        p_tr = reg.predict(X.iloc[tr])
        oof_reg[va] = reg.predict(X.iloc[va])
        oof_cls[va] = cut_by_shares(p_tr, y[tr], oof_reg[va])
        clf = lgb.train(BPARAMS, lgb.Dataset(X.iloc[tr], long_stay[tr], categorical_feature=cats), num_boost_round=400)
        oof_long[va] = clf.predict(X.iloc[va])
        gain += clf.feature_importance("gain")
    fold_qwk = [cohen_kappa_score(y[va], oof_cls[va], weights="quadratic") for _, va in folds]
    results.append(dict(stage=name, qwk=cohen_kappa_score(y, oof_cls, weights="quadratic"),
                        qwk_fold_sd=float(np.std(fold_qwk)), auc_long=roc_auc_score(long_stay, oof_long),
                        brier_long=brier_score_loss(long_stay, oof_long)))
    last = (feats, oof_reg, oof_cls, oof_long, gain)

print(f"rows {len(df)}, photos found {has.mean():.3f}, long-stay share {long_stay.mean():.3f}, "
      f"constant Brier {brier_score_loss(long_stay, np.full(len(df), long_stay.mean())):.4f}")
print(f"{'stage':24s} {'QWK':>6s} {'sd':>6s} {'AUC4':>6s} {'Brier4':>7s}")
for r in results:
    print(f"{r['stage']:24s} {r['qwk']:6.3f} {r['qwk_fold_sd']:6.3f} {r['auc_long']:6.3f} {r['brier_long']:7.4f}")

feats, oof_reg, oof_cls, oof_long, gain = last
imp = pd.Series(gain / gain.sum(), index=feats).sort_values(ascending=False)
print("\nlong-stay model, top features by gain share:")
print(imp.head(15).round(3).to_string())

pd.DataFrame({"PetID": df.PetID, "RescuerID": df.RescuerID, "y": y, "oof_reg": oof_reg, "oof_cls": oof_cls,
              "p_long": oof_long}).to_csv(os.path.join(out_dir, "oof.csv"), index=False)
with open(os.path.join(out_dir, "results.json"), "w") as fh:
    json.dump({"stages": results, "importance_long": imp.round(4).to_dict()}, fh, indent=1)
print(f"\nsaved {out_dir}/oof.csv and results.json")
