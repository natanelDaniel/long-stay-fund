"""Final adoption-wait model: grouped CV report, fit on all data, export for the browser.

Usage:
  python -P -E build_model.py <train.csv> <adopt_train_dino.npz> <photo_heads.json> <models_out_dir> <report_dir>

CV (5 folds grouped by rescuer) of one LightGBM multiclass model (5 classes), which gives
QWK, the long-stay probability and expected days in care from the same probabilities.
(The v1 regression + binary baseline is in results/v1.)
Exports to models_out_dir: text_model.json, image_model.json, trees.json.
Writes report_dir/cv.json, report_dir/oof_multi.csv and web/tools fixtures for the JS parity test
(synthetic listings from parity_fixtures.py, never real ones).
The text vocabulary follows the privacy rule in features.text_tfidf.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import brier_score_loss, cohen_kappa_score, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from features import (CATS, CLASS_DAYS, FEATURES, listing_features, photo_head_features, standard_listing,  # noqa: E402
                      standard_reference, text_tfidf)
from parity_fixtures import fixture_records, synthetic_listings  # noqa: E402

train_csv, dino_npz, heads_json, models_dir, report_dir = sys.argv[1:6]
os.makedirs(models_dir, exist_ok=True)
os.makedirs(report_dir, exist_ok=True)
SEED = 42
TEXT_ALPHA, IMAGE_ALPHA = 3.0, 1000.0

df = pd.read_csv(train_csv)
y = df.AdoptionSpeed.values
long_stay = (y == 4).astype(int)
desc = df.Description.fillna("")
X = listing_features(df, df.groupby("RescuerID").PetID.transform("count"))

dino = np.load(dino_npz)
assert list(dino["ids"]) == df.PetID.astype(str).tolist()
found = dino["found"]
E64 = dino["emb"].astype(np.float64)  # float64 like the browser (JS numbers)
emb_mu, emb_sd = E64[found].mean(0), E64[found].std(0) + 1e-6
Z = (E64 - emb_mu) / emb_sd
heads = json.load(open(heads_json))
X = pd.concat([X, photo_head_features(dino["emb"], found, heads)], axis=1)

folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, y, df.RescuerID))

# Out-of-fold text and image scores (also used as the training values of the final stacker).
X["text_score"], X["image_score"] = 0.0, np.nan
for tr, va in folds:
    vec, t_tr = text_tfidf(desc.iloc[tr], df.RescuerID.iloc[tr])
    r = Ridge(alpha=TEXT_ALPHA).fit(t_tr, y[tr])
    X.loc[X.index[va], "text_score"] = r.predict(vec.transform(desc.iloc[va]))
    tr_h, va_h = tr[found[tr]], va[found[va]]
    ri = Ridge(alpha=IMAGE_ALPHA).fit(Z[tr_h], y[tr_h])
    X.loc[X.index[va_h], "image_score"] = ri.predict(Z[va_h])
X = X[FEATURES].astype(float)

BASE = dict(learning_rate=0.03, num_leaves=31, min_child_samples=30, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED)


def cut_by_shares(train_pred, train_y, pred):
    shares = np.bincount(train_y, minlength=5).cumsum()[:-1] / len(train_y)
    return np.digitize(pred, np.quantile(train_pred, shares))


# One early-stopping probe on a rescuer-grouped 80/20 split picks the number of rounds
# (cheaper than a probe per fold; the v1 regression + binary numbers are in results/v1).
m_params = dict(BASE, objective="multiclass", num_class=5)
p_tr, p_va = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 1).split(X, y, df.RescuerID))
probe = lgb.train(m_params, lgb.Dataset(X.iloc[p_tr], y[p_tr], categorical_feature=CATS), 2000,
                  valid_sets=[lgb.Dataset(X.iloc[p_va], y[p_va], categorical_feature=CATS)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
n_rounds = probe.best_iteration
print(f"probe: best iteration {n_rounds}", flush=True)

oof_prob = np.zeros((len(df), 5))
oof_multi_cls = np.zeros(len(df), dtype=int)
for k, (tr, va) in enumerate(folds):
    m = lgb.train(m_params, lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=CATS), n_rounds)
    oof_prob[va] = m.predict(X.iloc[va])
    ev_tr = m.predict(X.iloc[tr]) @ np.arange(5)
    oof_multi_cls[va] = cut_by_shares(ev_tr, y[tr], oof_prob[va] @ np.arange(5))
    print(f"fold {k} done", flush=True)

true_days = CLASS_DAYS[y]
exp_days = oof_prob @ CLASS_DAYS
prior = np.bincount(y, minlength=5) / len(y)
fold_qwk = [cohen_kappa_score(y[va], oof_multi_cls[va], weights="quadratic") for _, va in folds]
cv = {
    "multi": {"qwk": cohen_kappa_score(y, oof_multi_cls, weights="quadratic"), "qwk_fold_sd": float(np.std(fold_qwk)),
              "auc_long": roc_auc_score(long_stay, oof_prob[:, 4]), "brier_long": brier_score_loss(long_stay, oof_prob[:, 4]),
              "brier_long_prior": brier_score_loss(long_stay, np.full(len(y), long_stay.mean())),
              "logloss": log_loss(y, oof_prob), "logloss_prior": log_loss(y, np.tile(prior, (len(y), 1))),
              "days_mae": float(np.abs(exp_days - true_days).mean()),
              "days_mae_prior": float(np.abs(prior @ CLASS_DAYS - true_days).mean()),
              "n_rounds": n_rounds},
}
for k, v in cv.items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()}, flush=True)

pd.DataFrame({"PetID": df.PetID, "y": y, **{f"p{k}": oof_prob[:, k] for k in range(5)},
              "exp_days": exp_days, "cls": oof_multi_cls}).to_csv(os.path.join(report_dir, "oof_multi.csv"), index=False)

# ---- Fit on all data and export ----
n_final = int(n_rounds * 1.1)
final = lgb.train(dict(BASE, objective="multiclass", num_class=5),
                  lgb.Dataset(X, y, categorical_feature=CATS), n_final)
vec, t_all = text_tfidf(desc, df.RescuerID)
text_ridge = Ridge(alpha=TEXT_ALPHA).fit(t_all, y)
img_ridge = Ridge(alpha=IMAGE_ALPHA).fit(Z[found], y[found])

terms = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
json.dump({"terms": terms, "idf": np.round(vec.idf_, 6).tolist(), "w": np.round(text_ridge.coef_, 6).tolist(),
           "b": float(text_ridge.intercept_), "ngram_max": 2, "sublinear_tf": True},
          open(os.path.join(models_dir, "text_model.json"), "w", encoding="utf-8"), ensure_ascii=False)
json.dump({"mean": np.round(emb_mu, 6).tolist(), "std": np.round(emb_sd, 6).tolist(),
           "w": np.round(img_ridge.coef_, 7).tolist(), "b": float(img_ridge.intercept_)},
          open(os.path.join(models_dir, "image_model.json"), "w"))


def flatten(node, out):
    """Pre-order flatten of one LightGBM tree. Children >= 0 are nodes, < 0 are ~leaf index."""
    if "leaf_value" in node:
        out["v"].append(node["leaf_value"])
        return ~(len(out["v"]) - 1)
    i = len(out["f"])
    for k in ("f", "t", "c", "dl", "m", "l", "r"):
        out[k].append(None)
    out["f"][i] = node["split_feature"]
    if node["decision_type"] == "==":
        out["c"][i], out["t"][i] = 1, [int(c) for c in str(node["threshold"]).split("||")]
    else:
        out["c"][i], out["t"][i] = 0, node["threshold"]
    out["dl"][i] = int(node["default_left"])
    out["m"][i] = {"None": 0, "Zero": 1, "NaN": 2}[node["missing_type"]]
    out["l"][i] = flatten(node["left_child"], out)
    out["r"][i] = flatten(node["right_child"], out)
    return i


dump = final.dump_model()
trees = []
for t in dump["tree_info"]:
    out = {k: [] for k in ("f", "t", "c", "dl", "m", "l", "r", "v")}
    root = flatten(t["tree_structure"], out)
    out["root"] = root
    trees.append(out)
photo_cols = ["image_score", "paw_score"] + [c for c in FEATURES if c.startswith("p_")]
photo_defaults = {c: float(X.loc[found, c].median()) for c in photo_cols}  # "typical photo" for the add-a-photo what-if
json.dump({"features": FEATURES, "num_class": 5, "class_days": CLASS_DAYS.tolist(), "trees": trees,
           "photo_defaults": photo_defaults, "cv": cv["multi"], "n_train": int(len(df))},
          open(os.path.join(models_dir, "trees.json"), "w"), separators=(",", ":"))
reference = standard_reference(X, found)  # the standard listing behind every care goal
json.dump(reference, open(os.path.join(models_dir, "standard_listing.json"), "w", newline="\n"), indent=1)
final.save_model(os.path.join(report_dir, "final_multiclass.txt"))
json.dump(cv, open(os.path.join(report_dir, "cv.json"), "w"), indent=1)

# Fixtures for the JS parity test: synthetic listings + photo vectors + expected outputs.
test_csv = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(train_csv))), "test", "test.csv")
real = [df] + ([pd.read_csv(test_csv)] if os.path.exists(test_csv) else [])
rows, emb_s, has_s = synthetic_listings(df, real, terms, emb_mu, emb_sd, X.rescuer_count.to_numpy())
xs = pd.concat([listing_features(rows, rows.rescuer_count), photo_head_features(emb_s, has_s, heads)], axis=1)
xs["text_score"] = text_ridge.predict(vec.transform(rows.Description.fillna("")))
xs["image_score"] = np.where(has_s, img_ridge.predict((emb_s.astype(np.float64) - emb_mu) / emb_sd), np.nan)
xs = xs[FEATURES].astype(float)
fixtures = fixture_records(rows, emb_s, has_s, xs, final.predict(xs), final.predict(standard_listing(xs, reference)))
tools_dir = os.path.join(os.path.dirname(models_dir.rstrip("/\\")), "..", "tools")
os.makedirs(tools_dir, exist_ok=True)
json.dump(fixtures, open(os.path.join(tools_dir, "predict_fixtures.json"), "w", encoding="utf-8"), ensure_ascii=False)
sizes = {f: os.path.getsize(os.path.join(models_dir, f)) // 1024 for f in ("trees.json", "text_model.json", "image_model.json")}
print(f"final multiclass: {n_final} rounds x 5 classes = {len(trees)} trees; sizes KB {sizes}")
