"""Feature definitions shared by training, export and demo scoring.

Every feature here must be computable in the browser from what a rescuer types in, the
rescuer's listing count and the first photo's DINOv2 embedding. src/ml/predict.ts mirrors
this file; tools/predict-parity checks that both give the same numbers.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage",
         "Human", "Occlusion", "Info", "Blur"]
PHOTO_COLS = ["paw_score"] + ["p_" + f.lower().replace(" ", "_") for f in FLAGS]
LISTING = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
           "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State",
           "VideoAmt", "PhotoAmt", "desc_words", "has_name", "pure_breed"]
FEATURES = LISTING + ["rescuer_count", "text_score", "image_score"] + PHOTO_COLS
CATS = ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State", "Gender"]
NO_NAME = "no name|unknown|not named"
# Days represented by each AdoptionSpeed class, capped at the 100-day horizon of the data.
CLASS_DAYS = np.array([0.0, 4.0, 19.0, 60.5, 100.0])
TFIDF = dict(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)
MIN_RESCUERS = 5  # privacy: a text term must be used by this many different rescuers
MAX_TOP_SHARE = 0.8  # privacy: and no one rescuer may have written this share of the descriptions using it


def text_tfidf(desc: pd.Series, rescuers) -> tuple:
    """TF-IDF fitted on `desc`, with the privacy rule on its vocabulary (same rule as the notebook).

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


def listing_features(df: pd.DataFrame, rescuer_count: pd.Series) -> pd.DataFrame:
    """Columns that come straight from the listing form."""
    out = df[[c for c in LISTING if c in df.columns]].copy()
    desc = df.Description.fillna("")
    out["desc_words"] = desc.str.split().str.len()
    name = df.Name.fillna("")
    out["has_name"] = ((name.str.strip() != "") & ~name.str.lower().str.contains(NO_NAME)).astype(float)
    out["pure_breed"] = (((df.Breed2 == 0) | (df.Breed2 == df.Breed1)) & (df.Breed1 != 307)).astype(float)
    out["rescuer_count"] = rescuer_count.values
    return out


def photo_head_features(emb: np.ndarray, found: np.ndarray, heads: dict) -> pd.DataFrame:
    """Pawpularity appeal score and photo-flag probabilities from the exported heads JSON."""
    mu, sd = np.array(heads["mean"]), np.array(heads["std"])
    z = (emb - mu) / sd
    cols = {}
    h = heads["heads"]["pawpularity"]
    cols["paw_score"] = z @ np.array(h["w"]) + h["b"]
    for f in FLAGS:
        h = heads["heads"][f]
        cols["p_" + f.lower().replace(" ", "_")] = 1 / (1 + np.exp(-(z @ np.array(h["w"]) + h["b"])))
    out = pd.DataFrame(cols)
    out.loc[~found, :] = np.nan
    return out


# The features a listing controls. The standard listing gives each of them one fixed value per pet type.
LISTING_CONTROLLED = ["Fee", "VideoAmt", "PhotoAmt", "desc_words", "has_name", "text_score", "image_score"] + PHOTO_COLS


def standard_reference(X: pd.DataFrame, found) -> dict:
    """The standard listing for dogs ("1") and cats ("2"), as in the notebook: 5 photos, 80 words, a
    name, no fee or video, and the median text and photo features of the training listings that meet
    every listing-doctor target (5+ photos, 60+ words, a name, no fee, a main photo that passes every
    photo check). X must hold out-of-fold text and image scores."""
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
