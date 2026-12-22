# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Long Stay Fund: the model behind the fundraising system
#
# **Long Stay Fund** raises money for the pets that wait longest for a home. A model trained on
# 14,993 real PetFinder.my listings predicts how long each pet will wait. The website ranks
# pets by that need, turns each pet's expected days in care into a care goal donors can fund,
# and gives rescuers a free "listing doctor" that checks their photo and listing before they
# publish. Everything runs in the visitor's browser, so the running cost is close to zero.
#
# This notebook is the data science behind it, end to end:
#
# 1. What the data says about who waits longest
# 2. Photo embeddings with the same ONNX model the website runs
# 3. Photo-quality checks trained on the Pawpularity photos, and which of them matter for adoption
# 4. The adoption-wait model: baselines, an ablation, grouped cross-validation, calibration
# 5. Error analysis
# 6. Export to the browser (and a parity check), scoring the demo pets, and the care-goal maths
#
# **Validation rule used everywhere:** folds are grouped by `RescuerID`, so no rescuer's pets
# appear in both training and validation. The site will mostly see new rescuers, so this is
# the honest setting.

# %%
import glob
import json
import os
import sys
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (brier_score_loss, cohen_kappa_score, log_loss, mean_squared_error,
                             roc_auc_score)
from sklearn.model_selection import KFold, StratifiedGroupKFold

ON_KAGGLE = os.path.isdir("/kaggle/working")
if not ON_KAGGLE and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")  # run as a script on a desktop: draw the charts off screen, never wait on a window
    warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")  # so plt.show() has nothing to show
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
# OUT gets only what is safe to publish: the site's model files, the model card and the synthetic
# parity fixtures. Embedding caches, the ONNX download and per-listing outputs go to PRIVATE, which
# on Kaggle is /kaggle/temp (not saved as notebook output). Locally both are notebook_out.
OUT = "/kaggle/working" if ON_KAGGLE else "notebook_out"
PRIVATE = "/kaggle/temp" if ON_KAGGLE else OUT
for d in (OUT, PRIVATE):
    os.makedirs(d, exist_ok=True)
pd.set_option("display.width", 140)


def find(pattern):
    """Locate a competition file wherever Kaggle mounts it (or a local copy)."""
    roots = ["/kaggle/input", os.environ.get("PF_DATA", "data/extracted")]
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(pattern)


ADOPT = os.path.dirname(os.path.dirname(find("petfinder-adoption-prediction/train/train.csv")))
PAW = os.path.dirname(find("petfinder-pawpularity-score/train.csv"))
train = pd.read_csv(os.path.join(ADOPT, "train", "train.csv"))
test = pd.read_csv(os.path.join(ADOPT, "test", "test.csv"))
paw = pd.read_csv(os.path.join(PAW, "train.csv"))
print(f"adoption train {train.shape}, test {test.shape}, pawpularity {paw.shape}")

# %% [markdown]
# ## 1. Who waits longest?
#
# `AdoptionSpeed`: 0 = same day, 1 = 1-7 days, 2 = 8-30 days, 3 = 31-90 days,
# 4 = **not adopted after 100 days**. That last group is the "long stay" this project is about.

# %%
y = train.AdoptionSpeed.values
long_stay = (y == 4).astype(int)
train["rescuer_listings"] = train.groupby("RescuerID").PetID.transform("count")
print("AdoptionSpeed shares:", train.AdoptionSpeed.value_counts(normalize=True).sort_index().round(3).to_dict())
print(f"long stay (not adopted in 100 days): {long_stay.mean():.1%}")


def long_share(by):
    return train.groupby(by, observed=True).apply(lambda d: pd.Series({"pets": len(d), "long stay": (d.AdoptionSpeed == 4).mean()}))


fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, (title, by) in zip(axes, [
    ("Rescuer's number of listings", pd.cut(train.rescuer_listings, [0, 1, 5, 20, 100, 1000], labels=["1", "2-5", "6-20", "21-100", "100+"])),
    ("Photos in the listing", pd.cut(train.PhotoAmt, [-1, 0, 1, 3, 6, 40], labels=["0", "1", "2-3", "4-6", "7+"])),
    ("Age (months)", pd.cut(train.Age, [-1, 2, 6, 12, 36, 300], labels=["0-2", "3-6", "7-12", "13-36", "37+"])),
]):
    s = long_share(by)
    ax.bar(s.index.astype(str), s["long stay"], color="#b5654a")
    ax.set_title(title)
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("share not adopted in 100 days")
    for i, v in enumerate(s["long stay"]):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=9)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Individual rescuers need the most help.** Pets listed by someone with a single listing
# were not adopted within 100 days 44% of the time, against 12% for rescuers with more than
# 100 listings. Listings without a photo: 62%. This is who the site is built for.
#
# **A trap for advice.** Vaccinated and sterilized pets look *slower* to be adopted, but only
# because they tend to be older (16 months on average, against 4 for unvaccinated pets). Within
# the same age band the gap disappears, and among pets over a year old the vaccinated ones even
# wait less (39% against 48%). A naive "what would change the prediction" tool would get this
# backwards, so the listing doctor never suggests anything about health care: it only suggests
# changes to the listing itself (photos, description, name, fee).

# %%
age_band = pd.cut(train.Age, [-1, 2, 6, 12, 300], labels=["0-2 m", "3-6 m", "7-12 m", "13+ m"])
print("mean age (months) by vaccinated (1 yes, 2 no, 3 not sure):", train.groupby("Vaccinated").Age.mean().round(1).to_dict())
print(pd.crosstab(age_band, train.Vaccinated, values=long_stay, aggfunc="mean").round(3))

# %% [markdown]
# ## 2. Photo embeddings
#
# The website runs **DINOv2-small, int8-quantized ONNX (24.5 MB, Apache 2.0)** in the browser
# with onnxruntime-web. We use the very same file here, so the features the model was trained on
# are the features the site computes. (We first looked at MobileCLIP, which is smaller, but its
# licence does not allow the open deployment the competition asks for.)
#
# One vector per photo: the CLS token plus the mean of the patch tokens (768 numbers).
# Preprocessing: shortest edge 256 (bicubic), centre crop 224, ImageNet mean/std.

# %%
MODEL_URL = "https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model_quantized.onnx"
model_path = os.path.join(PRIVATE, "dinov2-small-int8.onnx")
local_copy = "models/dinov2-small/model_quantized.onnx"
if os.path.exists(local_copy):
    model_path = local_copy
elif not os.path.exists(model_path):
    urllib.request.urlretrieve(MODEL_URL, model_path)
try:
    import onnxruntime as ort  # noqa: E402
except ImportError:  # not preinstalled on Kaggle images; same version as the project
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime==1.32.0"], check=True)
    import onnxruntime as ort  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(path):
    try:
        im = Image.open(path).convert("RGB")
    except OSError:
        return None
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    x = (np.asarray(im.crop((left, top, left + 224, top + 224)), dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


def embed(paths, cache_name):
    """Embeds image paths one photo at a time (missing files -> found=False). Cached in PRIVATE.

    One at a time on purpose: the int8 model quantizes its activations dynamically, with one scale
    for the whole input tensor, so a photo embedded in a batch of 32 gets a slightly different
    vector than the same photo alone. The browser embeds one photo at a time, so training does too.
    Throughput comes from running several single-photo sessions in parallel threads. A cache is
    reused only when it is marked as made this way, so vectors from a batched run are never used.
    """
    cache = os.path.join(PRIVATE, cache_name)
    if os.path.exists(cache):
        z = np.load(cache)
        if "one_at_a_time" in z.files:
            return z["emb"], z["found"]
        print(f"{cache_name}: cache not marked as made one photo at a time, embedding again")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
    emb = np.zeros((len(paths), 768), dtype=np.float32)
    found = np.zeros(len(paths), dtype=bool)

    def one(k):
        a = load_image(paths[k])
        if a is None:
            return k, None
        out = sess.run(None, {"pixel_values": a[None]})[0]
        return k, np.concatenate([out[0, 0, :], out[0, 1:, :].mean(axis=0)])

    t0 = time.time()
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        for k, v in pool.map(one, range(len(paths))):
            if v is not None:
                emb[k], found[k] = v, True
    print(f"{cache_name}: {found.sum()} of {len(paths)} photos in {time.time() - t0:.0f} s")
    np.savez_compressed(cache, emb=emb, found=found, one_at_a_time=True)
    return emb, found


E_tr, F_tr = embed([os.path.join(ADOPT, "train_images", f"{p}-1.jpg") for p in train.PetID], "adopt_train.npz")
E_te, F_te = embed([os.path.join(ADOPT, "test_images", f"{p}-1.jpg") for p in test.PetID], "adopt_test.npz")
E_paw, F_paw = embed([os.path.join(PAW, "train", f"{i}.jpg") for i in paw.Id], "paw_train.npz")

# %% [markdown]
# ## 3. Photo-quality checks (trained on Pawpularity)
#
# The Pawpularity data has 9,912 PetFinder.my photos with 12 hand-labelled flags (face visible,
# eyes, near, collage, text, ...) and an appeal score. We fit small linear "heads" on the
# embedding: a ridge regression for the appeal score and one logistic regression per flag.
# These heads are tiny (about 250 KB as JSON) and run in the browser on the same embedding.

# %%
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
Xp = E_paw[F_paw].astype(np.float64)
paw_f = paw[F_paw].reset_index(drop=True)
h_mu, h_sd = Xp.mean(0), Xp.std(0) + 1e-6
Xps = (Xp - h_mu) / h_sd
kf = KFold(5, shuffle=True, random_state=SEED)
yp = paw_f.Pawpularity.values.astype(float)
oof_paw = np.zeros(len(yp))
for tr, va in kf.split(Xps):
    oof_paw[va] = Ridge(alpha=3000.0).fit(Xps[tr], yp[tr]).predict(Xps[va])
rmse, rmse0 = mean_squared_error(yp, oof_paw) ** 0.5, yp.std()
print(f"appeal score: CV RMSE {rmse:.2f} vs {rmse0:.2f} for predicting the mean (corr {np.corrcoef(yp, oof_paw)[0, 1]:.2f})")
flag_auc = {}
for f in FLAGS:
    t, p = paw_f[f].values, np.zeros(len(paw_f))
    for tr, va in kf.split(Xps):
        p[va] = LogisticRegression(C=0.01, max_iter=2000).fit(Xps[tr], t[tr]).predict_proba(Xps[va])[:, 1]
    flag_auc[f] = roc_auc_score(t, p)
print(pd.DataFrame({"share": paw_f[FLAGS].mean(), "CV AUC": pd.Series(flag_auc)}).round(3))

heads = {"mean": h_mu.tolist(), "std": h_sd.tolist(), "heads": {}}
r = Ridge(alpha=3000.0).fit(Xps, yp)
heads["heads"]["pawpularity"] = {"type": "linear", "w": r.coef_.tolist(), "b": float(r.intercept_), "cv_rmse": rmse, "cv_rmse_mean_only": rmse0}
for f in FLAGS:
    lr = LogisticRegression(C=0.01, max_iter=2000).fit(Xps, paw_f[f].values)
    heads["heads"][f] = {"type": "logistic", "w": lr.coef_[0].tolist(), "b": float(lr.intercept_[0]), "cv_auc": flag_auc[f]}


def photo_features(emb, found):
    z = (emb.astype(np.float64) - h_mu) / h_sd
    cols = {"paw_score": z @ np.array(heads["heads"]["pawpularity"]["w"]) + heads["heads"]["pawpularity"]["b"]}
    for f in FLAGS:
        h = heads["heads"][f]
        cols["p_" + f.lower().replace(" ", "_")] = 1 / (1 + np.exp(-(z @ np.array(h["w"]) + h["b"])))
    out = pd.DataFrame(cols)
    out.loc[~found, :] = np.nan
    return out


P_tr = photo_features(E_tr, F_tr)

# %% [markdown]
# ### Which photo checks actually matter for adoption?
#
# A check is only useful advice if photos that pass it go with shorter waits. We compare the
# long-stay rate with and without each predicted trait, overall and among pets up to 3 months
# old (to take age out of the picture).

# %%
d_long = long_stay[F_tr]
young = (train.Age.values <= 3)[F_tr]
rows = []
for c in ["p_face", "p_eyes", "p_near", "p_collage", "p_info", "p_group", "p_human", "p_blur", "p_occlusion"]:
    pres = P_tr[c].values[F_tr] >= 0.5
    rows.append({"trait": c[2:], "share of photos": pres.mean(),
                 "long stay if present": d_long[pres].mean(), "if absent": d_long[~pres].mean(),
                 "diff (pp)": 100 * (d_long[pres].mean() - d_long[~pres].mean()),
                 "diff, pets <= 3 months (pp)": 100 * (d_long[young & pres].mean() - d_long[young & ~pres].mean())})
print(pd.DataFrame(rows).round(3).to_string(index=False))

# %% [markdown]
# Face, eyes, a close framing go with shorter waits; collages, text on the photo and several
# pets in one photo go with longer ones, overall and among young pets. **Blur and occlusion show
# no consistent link, so the site does not give advice about them.** These are associations in
# past listings, and the site says so next to the advice.
#
# ## 4. The adoption-wait model
#
# Every feature can be computed in the browser from what a rescuer types in, the number of pets
# they have listed, and the first photo. (The original competition's Google Vision and Natural
# Language files are not used: the site could not reproduce them for a new listing for free.)
#
# **Privacy:** the published text model keeps only words and word pairs that at least five
# different rescuers used, drops those where one rescuer wrote 80% or more of the listings that use
# them, and drops every term with non-ASCII letters, so a name or sentence that only one or a few
# rescuers wrote cannot enter it (a name that many rescuers use can).

# %%
LISTING = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
           "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
           "desc_words", "has_name", "pure_breed"]
CATS = ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State", "Gender"]
PHOTO_COLS = ["paw_score"] + ["p_" + f.lower().replace(" ", "_") for f in FLAGS]
FEATURES = LISTING + ["rescuer_count", "text_score", "image_score"] + PHOTO_COLS
CLASS_DAYS = np.array([0.0, 4.0, 19.0, 60.5, 100.0])  # days per class, capped at the 100-day horizon


def listing_features(df):
    out = df[[c for c in LISTING if c in df.columns]].copy()
    desc = df.Description.fillna("")
    out["desc_words"] = desc.str.split().str.len()
    name = df.Name.fillna("")
    out["has_name"] = ((name.str.strip() != "") & ~name.str.lower().str.contains("no name|unknown|not named")).astype(float)
    out["pure_breed"] = (((df.Breed2 == 0) | (df.Breed2 == df.Breed1)) & (df.Breed1 != 307)).astype(float)
    out["rescuer_count"] = df.groupby("RescuerID").PetID.transform("count").values
    return out


# The features a listing controls. The standard listing gives each of them one fixed value per pet type.
LISTING_CONTROLLED = ["Fee", "VideoAmt", "PhotoAmt", "desc_words", "has_name", "text_score", "image_score"] + PHOTO_COLS


def standard_reference(X: pd.DataFrame, found) -> dict:
    """The standard listing for dogs ("1") and cats ("2"): 5 photos, 80 words, a name, no fee or video,
    and the median text and photo features of the training listings that meet every listing-doctor
    target (5+ photos, 60+ words, a name, no fee, a main photo that passes every photo check)."""
    found = pd.Series(np.asarray(found, dtype=bool), index=X.index)
    passes = (found & (X.p_face >= 0.5) & (X.p_eyes >= 0.5) & (X.p_near >= 0.5) & (X.p_collage < 0.5)
              & (X.p_info < 0.5) & ((X.Quantity != 1) | (X.p_group < 0.5)))
    target = passes & (X.PhotoAmt >= 5) & (X.desc_words >= 60) & (X.has_name == 1) & (X.Fee == 0)
    fixed = {"Fee": 0.0, "VideoAmt": 0.0, "PhotoAmt": 5.0, "desc_words": 80.0, "has_name": 1.0}
    return {str(t): {**fixed, **{c: float(X.loc[target & (X.Type == t), c].median())
                                 for c in LISTING_CONTROLLED if c not in fixed}} for t in (1, 2)}


def standard_listing(X: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """The same pet with the standard listing (mirrors standardListing in predict.ts).

    Every listing-controlled feature takes the reference value for the pet's type, so nothing in the
    listing can move this prediction. Care goals and feed ranking use min(as listed, standard listing):
    no listing can give a pet a bigger goal or a higher feed score than the standard listing would.
    """
    out = X.copy()
    for t, ref in reference.items():
        rows = out.Type == float(t)
        for k, v in ref.items():
            out.loc[rows, k] = v
    return out


def better_listing(X: pd.DataFrame, quantity, found, photo_defaults: dict) -> pd.DataFrame:
    """The same listing made better: 4+ photos, 80+ words, a name, no fee and a clear main photo.

    Used only for the estimate of shorter stays from better listings. Care goals use standard_listing.
    """
    out = X.copy()
    out["PhotoAmt"] = np.maximum(out["PhotoAmt"], 4)
    out["desc_words"] = np.maximum(out["desc_words"], 80)
    out["has_name"] = 1.0
    out["Fee"] = 0.0
    no_photo = ~np.asarray(found, dtype=bool)
    for k, v in photo_defaults.items():
        out.loc[no_photo, k] = v
    out["p_face"] = np.maximum(out["p_face"], 0.9)
    out["p_eyes"] = np.maximum(out["p_eyes"], 0.85)
    out["p_near"] = np.maximum(out["p_near"], 0.9)
    out["p_collage"] = np.minimum(out["p_collage"], 0.05)
    out["p_info"] = np.minimum(out["p_info"], 0.05)
    single = np.asarray(quantity) == 1
    out.loc[single, "p_group"] = np.minimum(out.loc[single, "p_group"], 0.05)
    return out


desc_tr = train.Description.fillna("")
Z_mu, Z_sd = E_tr[F_tr].astype(np.float64).mean(0), E_tr[F_tr].astype(np.float64).std(0) + 1e-6
Z_tr = (E_tr.astype(np.float64) - Z_mu) / Z_sd
X = pd.concat([listing_features(train), P_tr], axis=1)
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(train, y, train.RescuerID))

# Out-of-fold scores from the description (TF-IDF + ridge) and the photo embedding (ridge),
# each fitted only on training folds; they become two features of the tree model.
TFIDF = dict(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)
MIN_RESCUERS = 5  # privacy: a term must be used by this many different rescuers
MAX_TOP_SHARE = 0.8  # privacy: and no one rescuer may have written this share of the descriptions using it


def text_tfidf(desc, rescuers):
    """TF-IDF fitted on `desc`, with the privacy rule on its vocabulary.

    A term (word or word pair, tokenized exactly as TfidfVectorizer does) is kept when it is plain
    ASCII, descriptions from at least MIN_RESCUERS different rescuers use it, and no one rescuer
    wrote MAX_TOP_SHARE or more of those descriptions. So a name or sentence that only one or a few
    rescuers wrote cannot get in (a name that many rescuers use can).
    Among the kept terms, min_df and the max_features cap work as in sklearn (the most frequent
    terms over all descriptions; ties go to the alphabetically first term, so every machine
    picks the same list). Returns the fitted vectorizer and the TF-IDF matrix of `desc`.
    """
    cv = CountVectorizer(ngram_range=TFIDF["ngram_range"], min_df=TFIDF["min_df"])
    counts = cv.fit_transform(desc)  # descriptions x terms, terms in alphabetical order
    terms = cv.get_feature_names_out()
    who = pd.factorize(np.asarray(rescuers))[0]
    by_rescuer = sparse.csr_matrix((np.ones(len(who)), (who, np.arange(len(who)))))  # rescuers x descriptions
    docs = (by_rescuer @ (counts > 0).astype(float)).tocsc()  # rescuers x terms: descriptions using the term
    n_rescuers = np.asarray((docs > 0).sum(axis=0)).ravel()
    top_share = docs.max(axis=0).toarray().ravel() / np.asarray(docs.sum(axis=0)).ravel()
    shared = (n_rescuers >= MIN_RESCUERS) & (top_share < MAX_TOP_SHARE)
    keep = shared & np.array([t.isascii() for t in terms])
    tf = np.asarray(counts.sum(axis=0)).ravel()
    chosen = np.sort(np.where(keep)[0][np.argsort(-tf[keep], kind="stable")[:TFIDF["max_features"]]])
    print(f"text vocabulary: {len(terms)} terms in >= {TFIDF['min_df']} descriptions, "
          f"{(n_rescuers >= MIN_RESCUERS).sum()} used by >= {MIN_RESCUERS} rescuers, {shared.sum()} of them with under "
          f"{MAX_TOP_SHARE:.0%} of their descriptions from one rescuer, {keep.sum()} of these ASCII, kept {len(chosen)}")
    vec = TfidfVectorizer(vocabulary=terms[chosen].tolist(), ngram_range=TFIDF["ngram_range"], sublinear_tf=TFIDF["sublinear_tf"])
    return vec, vec.fit_transform(desc)


X["text_score"], X["image_score"] = 0.0, np.nan
for tr, va in folds:
    vec, T_tr = text_tfidf(desc_tr.iloc[tr], train.RescuerID.iloc[tr])
    X.loc[X.index[va], "text_score"] = Ridge(alpha=3.0).fit(T_tr, y[tr]).predict(vec.transform(desc_tr.iloc[va]))
    tr_h, va_h = tr[F_tr[tr]], va[F_tr[va]]
    X.loc[X.index[va_h], "image_score"] = Ridge(alpha=1000.0).fit(Z_tr[tr_h], y[tr_h]).predict(Z_tr[va_h])
X = X[FEATURES].astype(float)

BASE = dict(learning_rate=0.03, num_leaves=31, min_child_samples=30, feature_fraction=0.8, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED)
MULTI = dict(BASE, objective="multiclass", num_class=5)


def cut_by_shares(train_pred, train_y, pred):
    """Turns expected class into a class 0-4 with the training fold's class shares (for QWK)."""
    shares = np.bincount(train_y, minlength=5).cumsum()[:-1] / len(train_y)
    return np.digitize(pred, np.quantile(train_pred, shares))


def cv_multiclass(feats, rounds):
    cats = [c for c in CATS if c in feats]
    prob, cls = np.zeros((len(train), 5)), np.zeros(len(train), dtype=int)
    for tr, va in folds:
        m = lgb.train(MULTI, lgb.Dataset(X[feats].iloc[tr], y[tr], categorical_feature=cats), rounds)
        prob[va] = m.predict(X[feats].iloc[va])
        cls[va] = cut_by_shares(m.predict(X[feats].iloc[tr]) @ np.arange(5), y[tr], prob[va] @ np.arange(5))
    return prob, cls


# Number of boosting rounds: one early-stopping probe on a rescuer-grouped 80/20 split.
p_tr, p_va = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 1).split(X, y, train.RescuerID))
probe = lgb.train(MULTI, lgb.Dataset(X.iloc[p_tr], y[p_tr], categorical_feature=CATS), 2000,
                  valid_sets=[lgb.Dataset(X.iloc[p_va], y[p_va], categorical_feature=CATS)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
N_ROUNDS = probe.best_iteration
print("boosting rounds:", N_ROUNDS)

# %% [markdown]
# ### Ablation: what each input adds
#
# Each row adds inputs to the previous one. QWK is the original competition's metric
# (quadratic weighted kappa on the 5 classes; 0 = chance). AUC is for the long-stay flag.

# %%
stages = {
    "age + type only": ["Type", "Age"],
    "all listing fields": LISTING,
    "+ rescuer's listing count": LISTING + ["rescuer_count"],
    "+ description text": LISTING + ["rescuer_count", "text_score"],
    "+ photo embedding": LISTING + ["rescuer_count", "text_score", "image_score"],
    "+ photo-quality checks (final)": FEATURES,
}
rows, final_prob, final_cls = [], None, None
for name, feats in stages.items():
    prob, cls = cv_multiclass(feats, N_ROUNDS)
    rows.append({"inputs": name, "QWK": cohen_kappa_score(y, cls, weights="quadratic"),
                 "long-stay AUC": roc_auc_score(long_stay, prob[:, 4]),
                 "long-stay Brier": brier_score_loss(long_stay, prob[:, 4])})
    final_prob, final_cls = prob, cls
ablation = pd.DataFrame(rows)
final_metrics = rows[-1]
print(ablation.round(3).to_string(index=False))
print(f"\nconstant-guess Brier {brier_score_loss(long_stay, np.full(len(y), long_stay.mean())):.4f}")

# %% [markdown]
# The photo is the biggest single gain after the basic listing fields. The description text adds
# little on top of the word count. The rescuer's listing count matters a lot, which is itself a
# finding: individual rescuers' pets wait much longer.
#
# ### Calibration and expected days in care
#
# The site shows probabilities and turns the class probabilities into **expected days in care
# within the first 100 days** (the data's horizon), so they must be calibrated.

# %%
exp_days = final_prob @ CLASS_DAYS
prior = np.bincount(y, minlength=5) / len(y)
print(f"multiclass log loss {log_loss(y, final_prob):.3f} vs {log_loss(y, np.tile(prior, (len(y), 1))):.3f} for class shares")
print(f"expected days, mean abs error {np.abs(exp_days - CLASS_DAYS[y]).mean():.1f} vs {np.abs(prior @ CLASS_DAYS - CLASS_DAYS[y]).mean():.1f} for a single guess")
bins = pd.cut(final_prob[:, 4], [0, .1, .2, .3, .4, .5, .6, .7, 1])
cal = pd.DataFrame({"p": final_prob[:, 4], "actual": long_stay}).groupby(bins, observed=True).mean()
fig, ax = plt.subplots(figsize=(4.5, 4.2))
ax.plot([0, 1], [0, 1], color="#999", lw=1)
ax.plot(cal.p, cal.actual, "o-", color="#b5654a")
ax.set_xlabel("predicted P(not adopted in 100 days)")
ax.set_ylabel("actual share")
ax.set_title("Calibration (out of fold)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Error analysis

# %%
err = pd.DataFrame({"y": y, "cls": final_cls, "p4": final_prob[:, 4], "long": long_stay, "Type": train.Type,
                    "age": pd.cut(train.Age, [-1, 2, 6, 12, 36, 300]),
                    "rescuer": pd.cut(train.rescuer_listings, [0, 1, 5, 20, 100, 1000]),
                    "photos": pd.cut(train.PhotoAmt, [-1, 0, 1, 3, 6, 40])})
for col in ["Type", "age", "rescuer", "photos"]:
    g = err.groupby(col, observed=True)[["y", "cls", "p4", "long"]].apply(lambda d: pd.Series({
        "pets": len(d), "QWK": cohen_kappa_score(d.y, d.cls, weights="quadratic"),
        "AUC": roc_auc_score(d.long, d.p4) if d.long.nunique() == 2 else np.nan, "long stay": d.long.mean()}))
    print(f"\nby {col}:\n{g.round(3)}")

# %% [markdown]
# The model is weakest for the largest rescuers (100+ listings) and for listings without photos.
# Large rescuers' pets are mostly adopted quickly, so there is less to rank; listings without a
# photo are exactly the ones the listing doctor asks to add one.
#
# ## 6. Export to the browser, demo scoring, care goals
#
# The final model is fitted on all 14,993 listings and exported as JSON: the LightGBM trees
# (about 0.9 MB), the TF-IDF vocabulary with ridge weights (about 1 MB) and the image ridge
# (44 KB). In the project repository a TypeScript port of every step is checked against this
# Python code on 120 synthetic listings (made at the end of this notebook): largest difference
# in any class probability 1e-16.

# %%
final = lgb.train(MULTI, lgb.Dataset(X, y, categorical_feature=CATS), int(N_ROUNDS * 1.1))
vec, T_all = text_tfidf(desc_tr, train.RescuerID)
text_ridge = Ridge(alpha=3.0).fit(T_all, y)
img_ridge = Ridge(alpha=1000.0).fit(Z_tr[F_tr], y[F_tr])


def flatten(node, out):
    if "leaf_value" in node:
        out["v"].append(node["leaf_value"])
        return ~(len(out["v"]) - 1)
    i = len(out["f"])
    for k in ("f", "t", "c", "dl", "m", "l", "r"):
        out[k].append(None)
    out["f"][i] = node["split_feature"]
    cat = node["decision_type"] == "=="
    out["c"][i] = int(cat)
    out["t"][i] = [int(c) for c in str(node["threshold"]).split("||")] if cat else node["threshold"]
    out["dl"][i], out["m"][i] = int(node["default_left"]), {"None": 0, "Zero": 1, "NaN": 2}[node["missing_type"]]
    out["l"][i], out["r"][i] = flatten(node["left_child"], out), flatten(node["right_child"], out)
    return i


trees = []
for t in final.dump_model()["tree_info"]:
    out = {k: [] for k in ("f", "t", "c", "dl", "m", "l", "r", "v")}
    out["root"] = flatten(t["tree_structure"], out)
    trees.append(out)
os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
photo_defaults = {c: float(X.loc[F_tr, c].median()) for c in ["image_score"] + PHOTO_COLS}  # for the "add a photo" what-if
json.dump({"features": FEATURES, "num_class": 5, "class_days": CLASS_DAYS.tolist(), "trees": trees,
           "photo_defaults": photo_defaults}, open(os.path.join(OUT, "models", "trees.json"), "w"), separators=(",", ":"))
reference = standard_reference(X, F_tr)  # the standard listing behind every care goal (out-of-fold text and image scores)
json.dump(reference, open(os.path.join(OUT, "models", "standard_listing.json"), "w", newline="\n"), indent=1)
print({t: {k: round(v, 3) for k, v in r.items()} for t, r in reference.items()})
json.dump({"terms": sorted(vec.vocabulary_, key=vec.vocabulary_.get), "idf": vec.idf_.tolist(),
           "w": text_ridge.coef_.tolist(), "b": float(text_ridge.intercept_)},
          open(os.path.join(OUT, "models", "text_model.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
json.dump({"mean": Z_mu.tolist(), "std": Z_sd.tolist(), "w": img_ridge.coef_.tolist(), "b": float(img_ridge.intercept_)},
          open(os.path.join(OUT, "models", "image_model.json"), "w"), separators=(",", ":"))
json.dump(heads, open(os.path.join(OUT, "models", "photo_heads.json"), "w"))
card = {
    "trainedOn": {"listings": int(len(train)), "rescuers": int(train.RescuerID.nunique()), "photos": int(F_tr.sum())},
    "adoptionModel": {"qwk": round(final_metrics["QWK"], 3), "aucLongStay": round(final_metrics["long-stay AUC"], 3),
                      "brierLongStay": round(final_metrics["long-stay Brier"], 4),
                      "brierPrior": round(brier_score_loss(long_stay, np.full(len(y), long_stay.mean())), 4),
                      "daysMae": round(float(np.abs(exp_days - CLASS_DAYS[y]).mean()), 1),
                      "daysMaePrior": round(float(np.abs(prior @ CLASS_DAYS - CLASS_DAYS[y]).mean()), 1)},
    "photoModel": {"pawpularityRmse": round(rmse, 2), "pawpularityRmseMeanOnly": round(float(rmse0), 2),
                   "flagAuc": {k: round(v, 3) for k, v in flag_auc.items()}},
    "longStayShare": round(float(long_stay.mean()), 3),
    # each row adds inputs to the one before (section 4), for the site's "How well it predicts"
    "ablation": [{"inputs": r["inputs"], "qwk": round(r["QWK"], 3), "auc": round(r["long-stay AUC"], 3)} for r in rows],
    # out-of-fold calibration of P(long stay), for the site's calibration chart
    "calibration": [{"predicted": round(float(r.p), 3), "actual": round(float(r.actual), 3), "n": int(n)}
                    for (_, r), n in zip(cal.iterrows(), pd.Series(final_prob[:, 4]).groupby(bins, observed=True).size())],
    "generated": time.strftime("%Y-%m-%d"),
}
json.dump(card, open(os.path.join(OUT, "models", "model_card.json"), "w", newline="\n"), indent=1)  # same bytes on every OS
print(card["adoptionModel"])
print({f: f"{os.path.getsize(os.path.join(OUT, 'models', f)) / 1e6:.2f} MB" for f in os.listdir(os.path.join(OUT, "models"))})

# %% [markdown]
# ### Scoring the demo pets and explaining each one
#
# The demo feed uses the original competition's test listings (never used for training). Each
# pet gets its long-stay probability, expected days in care and up to three plain-language
# reasons from TreeSHAP contributions to the long-stay class. These per-pet predictions describe
# individual competition listings, so they are kept out of the notebook's published output.

# %%
Xt = pd.concat([listing_features(test), photo_features(E_te, F_te)], axis=1)
Xt["text_score"] = text_ridge.predict(vec.transform(test.Description.fillna("")))
Xt["image_score"] = np.where(F_te, img_ridge.predict((E_te.astype(np.float64) - Z_mu) / Z_sd), np.nan)
Xt = Xt[FEATURES].astype(float)
pt = final.predict(Xt)
contrib = final.predict(Xt, pred_contrib=True)[:, 4 * (len(FEATURES) + 1):5 * (len(FEATURES) + 1) - 1]
DAILY_COST_RM = 3.3  # ~RM100 per animal per month in Malaysian rescues (SPCA KK, Save The Strays, Furry Friends Farm)
demo = pd.DataFrame({"PetID": test.PetID, "pLongStay": pt[:, 4], "expectedDays": pt @ CLASS_DAYS})
# Anti-gaming: the care goal and the feed ranking use the lower of "as listed" and "the same pet with
# the standard listing", which nothing in the listing can move. So no listing can give a pet a bigger
# goal or a higher feed score than the standard listing would.
pt_std = final.predict(standard_listing(Xt, reference))
goal_days = np.minimum(demo.expectedDays.values, pt_std @ CLASS_DAYS)
demo["careGoalRM"] = (goal_days * DAILY_COST_RM).round().astype(int)
demo["needScore"] = np.minimum(pt[:, 4], pt_std[:, 4])
cut_days = demo.expectedDays.values - goal_days  # never negative
lowered = cut_days > 0.5
print(f"goal lowered by the standard-listing cap for {lowered.mean():.0%} of test pets, "
      f"by {(cut_days / demo.expectedDays.values)[lowered].mean():.0%} on average")
saved = np.maximum(demo.expectedDays.values - final.predict(better_listing(Xt, test.Quantity.values, F_te, photo_defaults))
                   @ CLASS_DAYS, 0)
print(f"a better listing goes with {saved.mean():.1f} fewer expected days on average, "
      f"{saved[saved >= np.quantile(saved, 0.75)].mean():.1f} for the worst-listed quarter")


def age_text(m):
    return f"{m // 12} year{'s' if m // 12 > 1 else ''}" if m >= 12 else f"{m} months"


ROWS, CONTRIB = Xt, contrib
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


demo["reasons"] = [reasons(i) for i in range(len(demo))]
demo.to_csv(os.path.join(PRIVATE, "demo_predictions.csv"), index=False)  # input of src/make_demo_assets.py
show = demo.sort_values("pLongStay", ascending=False).head(6)
print(show[["PetID", "pLongStay", "expectedDays", "careGoalRM", "reasons"]].round(2).to_string(index=False))

# %% [markdown]
# ### The care-goal maths
#
# A pet's care goal is its expected days in care (first 100 days, never more than with the standard
# listing) times the daily cost of care.
# Below: what fully funding the care of the test-set pets would take, and how many sponsorships
# of one week each that is. The writeup turns this into a monthly fundraising estimate with
# published donation benchmarks.

# %%
high = demo.pLongStay >= 0.5
print(f"test pets: {len(demo)}; predicted long stay (p >= 0.5): {high.sum()} ({high.mean():.0%})")
print(f"care goal, all pets: RM {demo.careGoalRM.sum():,.0f}; long-stay pets only: RM {demo.loc[high, 'careGoalRM'].sum():,.0f}")
week = 7 * DAILY_COST_RM
print(f"one-week sponsorship = RM {week:.0f}; long-stay goals = {demo.loc[high, 'careGoalRM'].sum() / week:,.0f} sponsored weeks")

# %% [markdown]
# ### Fixtures for the browser parity test
#
# 120 synthetic listings, so that no competition listing is published: each listing field is
# drawn on its own from its training distribution, names come from a made-up list, descriptions
# mix random vocabulary terms with other words, capitals and punctuation, and photo vectors are
# random draws around the training mean. Their expected outputs come from the models above, and
# the repository's `tools/predict-parity.mts` runs the TypeScript model on them.

# %%
rng = np.random.default_rng(0)
N_FIX = 120
FIELDS = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
          "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"]
real = {tuple(r) for r in pd.concat([train[FIELDS], test[FIELDS]]).to_numpy(float).tolist()}


def clashes(df):
    return [j for j, r in enumerate(df[FIELDS].to_numpy(float).tolist()) if tuple(r) in real]


syn = pd.DataFrame({c: rng.choice(train[c].to_numpy(), N_FIX) for c in FIELDS})
while clash := clashes(syn):  # redraw any row whose fields all match a real listing
    for c in FIELDS:
        syn.loc[clash, c] = rng.choice(train[c].to_numpy(), len(clash))
NAMES = ["Captain Biskut", "Mochi-Two", "  sir pounce-a-lot ", "LUCKY STAR 7", "Kuih Lapis Jr", "Mx. Whiskerton",
         "no name yet (test)", "UNKNOWN #2", "Not named, synthetic", "", None]
syn["Name"] = [NAMES[k] for k in rng.integers(len(NAMES), size=N_FIX)]
terms = np.array(sorted(vec.vocabulary_, key=vec.vocabulary_.get))
OTHER = ["zorbel", "fixturely", "a", "I", "7", "2024", "don't", "well-behaved", "snake_case", "café", "naïve", "小猫", "🐶", "RM50"]


def synthetic_text(n_words):
    words = [str(rng.choice(terms)) if rng.random() < 0.8 else str(rng.choice(OTHER)) for _ in range(n_words)]
    words = [[w.lower(), w.upper(), w.title()][rng.integers(3)] + (str(rng.choice([",", ".", "!", "?", "...", ":", ")"]))
             if rng.random() < 0.15 else "") for w in words]
    return "".join(str(rng.choice([" ", " ", " ", "\n", "  "])) + w for w in words).strip()


syn["Description"] = [synthetic_text(k) for k in rng.choice(desc_tr.str.split().str.len().to_numpy(), N_FIX)]
syn.loc[[7, 47, 87], "Description"] = None  # no description
syn.loc[[23, 63], "Description"] = " \n "
syn.loc[103, "Description"] = "Zorbel fixturely, QWOPP!"  # no vocabulary term
has_photo = (syn.PhotoAmt.to_numpy() > 0) & (np.arange(N_FIX) % 10 != 0)  # some rows without a photo
E_syn = rng.normal(Z_mu, Z_sd, size=(N_FIX, len(Z_mu))).astype(np.float32)
rescuer_syn = rng.choice(X.rescuer_count.to_numpy(), N_FIX)

syn["PetID"] = [f"synthetic-{j}" for j in range(N_FIX)]
syn["RescuerID"] = syn.PetID
Xs = pd.concat([listing_features(syn), photo_features(E_syn, has_photo)], axis=1)
Xs["rescuer_count"] = rescuer_syn
Xs["text_score"] = text_ridge.predict(vec.transform(syn.Description.fillna("")))
Xs["image_score"] = np.where(has_photo, img_ridge.predict((E_syn.astype(np.float64) - Z_mu) / Z_sd), np.nan)
Xs = Xs[FEATURES].astype(float)
probs = final.predict(Xs)
standard_probs = final.predict(standard_listing(Xs, reference))
raw_cols = ["Type", "Name", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
            "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt", "Description"]


def plain(v):
    return None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)


fixtures = [{"raw": {c: plain(syn.at[j, c]) for c in raw_cols}, "rescuer_count": float(rescuer_syn[j]),
             "embedding": E_syn[j].astype(float).tolist() if has_photo[j] else None,
             "expected": {"features": [None if np.isnan(v) else float(v) for v in Xs.iloc[j].values],
                          "probs": probs[j].tolist(), "standard_probs": standard_probs[j].tolist()}} for j in range(N_FIX)]
json.dump(fixtures, open(os.path.join(OUT, "predict_fixtures.json"), "w", encoding="utf-8"), ensure_ascii=False)
print(f"parity fixtures: {N_FIX} synthetic listings, {(~has_photo).sum()} without a photo")
print("outputs:", sorted(os.listdir(OUT)))
