"""Score the demo pets (original test set, never trained on) with the final model.

Usage:
  python -P -E score_demo.py <adoption_dir> <train_dino.npz> <test_dino.npz> <photo_heads.json>
                             <final_multiclass.txt> <out_predictions.csv> <trees.json>

Refits the text and image ridges exactly as build_model.py does (both are deterministic; the
text vocabulary follows the privacy rule in features.text_tfidf), computes the same features,
and writes pLongStay, expectedDays, careGoalRM and up to three plain-language reasons from the
long-stay class's feature contributions (TreeSHAP).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from features import (CLASS_DAYS, FEATURES, PHOTO_COLS, listing_features, photo_head_features,  # noqa: E402
                      standard_listing, text_tfidf)

adopt_dir, train_npz, test_npz, heads_json, model_txt, out_csv, trees_json = sys.argv[1:8]
DAILY_COST_RM = 3.3
train = pd.read_csv(os.path.join(adopt_dir, "train", "train.csv"))
test = pd.read_csv(os.path.join(adopt_dir, "test", "test.csv"))
heads = json.load(open(heads_json))

vec, t_all = text_tfidf(train.Description.fillna(""), train.RescuerID)
text_ridge = Ridge(alpha=3.0).fit(t_all, train.AdoptionSpeed)
td = np.load(train_npz)
f = td["found"]
T64 = td["emb"].astype(np.float64)  # float64 like the browser (JS numbers)
mu, sd = T64[f].mean(0), T64[f].std(0) + 1e-6
img_ridge = Ridge(alpha=1000.0).fit(((T64 - mu) / sd)[f], train.AdoptionSpeed.values[f])

ed = np.load(test_npz)
assert list(ed["ids"]) == test.PetID.astype(str).tolist()
X = listing_features(test, test.groupby("RescuerID").PetID.transform("count"))
X = pd.concat([X, photo_head_features(ed["emb"], ed["found"], heads)], axis=1)
X["text_score"] = text_ridge.predict(vec.transform(test.Description.fillna("")))
X["image_score"] = np.where(ed["found"], img_ridge.predict((ed["emb"].astype(np.float64) - mu) / sd), np.nan)
X = X[FEATURES].astype(float)

booster = lgb.Booster(model_file=model_txt)
probs = booster.predict(X)
contrib = booster.predict(X, pred_contrib=True)
nf = len(FEATURES) + 1
c4 = contrib[:, 4 * nf:5 * nf - 1]  # long-stay class, without the bias column


def age_text(m):
    return f"{m // 12} year{'s' if m // 12 > 1 else ''}" if m >= 12 else f"{m} months"


ROWS, CONTRIB = X, c4
CHECKED = ["p_face", "p_eyes", "p_near", "p_collage", "p_info", "p_group"]  # the listing doctor's photo checks
look_idx = [FEATURES.index(c) for c in ["image_score"] + PHOTO_COLS if c not in CHECKED]
check_idx = [FEATURES.index(c) for c in CHECKED]


def photo_check_fails(row):
    """True when a photo check fails, with the listing doctor's thresholds (predict.ts photoReport)."""
    bad = row.p_face < 0.5 or row.p_eyes < 0.5 or row.p_near < 0.5 or row.p_collage >= 0.5 or row.p_info >= 0.5
    return bool(bad or (row.Quantity == 1 and row.p_group >= 0.5))


def reasons(i):
    """Up to three plain-language factors pushing this pet towards a long stay.

    Photo inputs form two reasons: how the pet looks (the image score and the traits we give no
    advice on), which a rescuer cannot change, and the six checked photo traits, named only when
    one of the listing doctor's checks fails, so the reason always matches the advice.
    """
    row, c = ROWS.iloc[i], CONTRIB[i].copy()
    has_photo = not np.isnan(row.paw_score)
    cand = {j: c[j] for j in range(len(FEATURES)) if j not in look_idx and j not in check_idx}
    cand["look"], cand["photo"] = c[look_idx].sum(), c[check_idx].sum()
    out = []
    for j, v in sorted(cand.items(), key=lambda kv: -kv[1]):
        if v < 0.05 or len(out) == 3:
            break
        name = j if j in ("look", "photo") else FEATURES[j]
        val = None if j in ("look", "photo") else row[name]
        text = {
            "look": f"{'Dogs' if row.Type == 1 else 'Cats'} with a similar look have waited longer" if has_photo else "No photo in the listing",
            "photo": ("Their main photo could be clearer" if photo_check_fails(row) else None) if has_photo else "No photo in the listing",
            "Age": f"Older pets wait longer ({age_text(int(val))} old)" if val is not None and val >= 6 else None,
            "PhotoAmt": ("No photo in the listing" if val == 0 else "Only one photo in the listing" if val == 1 else None) if val is not None else None,
            "desc_words": "Short description" if val is not None and val < 40 else None,
            "rescuer_count": "Listed by an individual rescuer" if val is not None and val <= 2 else None,
            "pure_breed": "Mixed breed" if val == 0 else None,
            "Breed1": "Mixed breed" if val == 307 else None,
            "Fee": f"Has an adoption fee (RM {int(val)})" if val is not None and val > 0 else None,
            "MaturitySize": "Large size" if val is not None and val >= 3 else None,
            "Color1": "Black coat" if val == 1 else None,
            "Health": "Has a health condition" if val is not None and val >= 2 else None,
            "FurLength": "Short coat" if val == 1 else None,
        }.get(name)
        if text and text not in out:
            out.append(text)
    return "|".join(out)


exp_days = probs @ CLASS_DAYS
reference = json.load(open(os.path.join(os.path.dirname(trees_json), "standard_listing.json")))
std = booster.predict(standard_listing(X, reference))  # the same pet with the standard listing
goal_days = np.minimum(exp_days, std @ CLASS_DAYS)
pd.DataFrame({"PetID": test.PetID, "pLongStay": probs[:, 4], "expectedDays": exp_days,
              "careGoalRM": np.round(goal_days * DAILY_COST_RM).astype(int),
              "needScore": np.minimum(probs[:, 4], std[:, 4]),
              "reasons": [reasons(i) for i in range(len(test))]}).to_csv(out_csv, index=False)
print(f"scored {len(test)} test pets; mean P(long stay) {probs[:, 4].mean():.3f}; written {out_csv}")
