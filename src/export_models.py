"""Re-export the browser models at full precision from the saved final model (no CV rerun).

Usage:
  python -P -E export_models.py <train.csv> <adopt_train_dino.npz> <photo_heads.json>
                                <final_multiclass.txt> <models_dir> <tools_dir>

The text and image ridges are refitted exactly as in build_model.py (both deterministic; the text
vocabulary follows the privacy rule in features.text_tfidf).
trees.json is not touched: it was dumped from the same booster as final_multiclass.txt.
Writes text_model.json, image_model.json (full float64 precision) and the parity fixtures
(synthetic listings from parity_fixtures.py, never real ones).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from features import FEATURES, listing_features, photo_head_features, presented_well, text_tfidf  # noqa: E402
from parity_fixtures import fixture_records, synthetic_listings  # noqa: E402

train_csv, dino_npz, heads_json, model_txt, models_dir, tools_dir = sys.argv[1:7]
df = pd.read_csv(train_csv)
y = df.AdoptionSpeed.values
desc = df.Description.fillna("")
dino = np.load(dino_npz)
assert list(dino["ids"]) == df.PetID.astype(str).tolist()
found = dino["found"]
E64 = dino["emb"].astype(np.float64)  # float64 like the browser (JS numbers)
emb_mu, emb_sd = E64[found].mean(0), E64[found].std(0) + 1e-6
Z = (E64 - emb_mu) / emb_sd

vec, t_all = text_tfidf(desc, df.RescuerID)
text_ridge = Ridge(alpha=3.0).fit(t_all, y)
img_ridge = Ridge(alpha=1000.0).fit(Z[found], y[found])

terms = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
json.dump({"terms": terms, "idf": vec.idf_.tolist(), "w": text_ridge.coef_.tolist(), "b": float(text_ridge.intercept_),
           "ngram_max": 2, "sublinear_tf": True},
          open(os.path.join(models_dir, "text_model.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
json.dump({"mean": emb_mu.astype(float).tolist(), "std": emb_sd.astype(float).tolist(),
           "w": img_ridge.coef_.tolist(), "b": float(img_ridge.intercept_)},
          open(os.path.join(models_dir, "image_model.json"), "w"), separators=(",", ":"))

# Parity fixtures: synthetic listings + photo vectors + expected outputs of this export.
heads = json.load(open(heads_json))
rescuer_count = df.groupby("RescuerID").PetID.transform("count")
test_csv = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(train_csv))), "test", "test.csv")
real = [df] + ([pd.read_csv(test_csv)] if os.path.exists(test_csv) else [])
rows, emb_s, has_s = synthetic_listings(df, real, terms, emb_mu, emb_sd, rescuer_count.to_numpy())
X = pd.concat([listing_features(rows, rows.rescuer_count), photo_head_features(emb_s, has_s, heads)], axis=1)
X["text_score"] = text_ridge.predict(vec.transform(rows.Description.fillna("")))
X["image_score"] = np.where(has_s, img_ridge.predict((emb_s.astype(np.float64) - emb_mu) / emb_sd), np.nan)
X = X[FEATURES].astype(float)
booster = lgb.Booster(model_file=model_txt)
probs = booster.predict(X)
photo_defaults = json.load(open(os.path.join(models_dir, "trees.json")))["photo_defaults"]
good_probs = booster.predict(presented_well(X, rows.Quantity.values, has_s, photo_defaults))
fixtures = fixture_records(rows, emb_s, has_s, X, probs, good_probs)
json.dump(fixtures, open(os.path.join(tools_dir, "predict_fixtures.json"), "w", encoding="utf-8"), ensure_ascii=False)
sizes = {f: os.path.getsize(os.path.join(models_dir, f)) // 1024 for f in ("trees.json", "text_model.json", "image_model.json")}
print(f"exported at full precision; sizes KB {sizes}; fixtures {len(fixtures)} (synthetic)")
