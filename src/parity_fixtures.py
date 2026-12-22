"""Synthetic listings for the browser parity test (web/tools/predict-parity.mts).

The fixture file may be published, so no competition listing may appear in it: each listing
field is drawn on its own from its training distribution (and a row is redrawn if all its fields
match a real listing), names come from a made-up list, descriptions mix random vocabulary terms
with other words, capitals and punctuation, and photo vectors are random draws around the
training mean. Same recipe, in the same draw order, as the notebook's last section.
"""
import numpy as np
import pandas as pd

FIELDS = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
          "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"]
RAW_COLS = ["Type", "Name", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
            "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt", "Description"]
NAMES = ["Captain Biskut", "Mochi-Two", "  sir pounce-a-lot ", "LUCKY STAR 7", "Kuih Lapis Jr", "Mx. Whiskerton",
         "no name yet (test)", "UNKNOWN #2", "Not named, synthetic", "", None]
OTHER = ["zorbel", "fixturely", "a", "I", "7", "2024", "don't", "well-behaved", "snake_case", "café", "naïve", "小猫", "🐶", "RM50"]


def synthetic_listings(train: pd.DataFrame, real: list, terms, emb_mean, emb_std, rescuer_counts, n: int = 120, seed: int = 0):
    """`n` made-up listings: returns (rows, emb, has_photo).

    train: the training table (field distributions and description lengths); real: tables of real
    listings no row may copy (e.g. [train, test]); terms: the text model's vocabulary;
    emb_mean, emb_std: per-dimension photo vector statistics; rescuer_counts: the training rows'
    rescuer listing counts. rows has RAW_COLS plus PetID, RescuerID and rescuer_count.
    """
    rng = np.random.default_rng(seed)
    seen = {tuple(r) for r in pd.concat([d[FIELDS] for d in real]).to_numpy(float).tolist()}

    def clashes(df):
        return [j for j, r in enumerate(df[FIELDS].to_numpy(float).tolist()) if tuple(r) in seen]

    rows = pd.DataFrame({c: rng.choice(train[c].to_numpy(), n) for c in FIELDS})
    while clash := clashes(rows):  # redraw any row whose fields all match a real listing
        for c in FIELDS:
            rows.loc[clash, c] = rng.choice(train[c].to_numpy(), len(clash))
    rows["Name"] = [NAMES[k] for k in rng.integers(len(NAMES), size=n)]
    terms = np.asarray(terms)

    def text(n_words):
        words = [str(rng.choice(terms)) if rng.random() < 0.8 else str(rng.choice(OTHER)) for _ in range(n_words)]
        words = [[w.lower(), w.upper(), w.title()][rng.integers(3)] + (str(rng.choice([",", ".", "!", "?", "...", ":", ")"]))
                 if rng.random() < 0.15 else "") for w in words]
        return "".join(str(rng.choice([" ", " ", " ", "\n", "  "])) + w for w in words).strip()

    lengths = train.Description.fillna("").str.split().str.len().to_numpy()
    rows["Description"] = [text(k) for k in rng.choice(lengths, n)]
    rows.loc[[j for j in (7, 47, 87) if j < n], "Description"] = None  # no description
    rows.loc[[j for j in (23, 63) if j < n], "Description"] = " \n "
    if n > 103:
        rows.loc[103, "Description"] = "Zorbel fixturely, QWOPP!"  # no vocabulary term
    has_photo = (rows.PhotoAmt.to_numpy() > 0) & (np.arange(n) % 10 != 0)  # some rows without a photo
    emb = rng.normal(emb_mean, emb_std, size=(n, len(emb_mean))).astype(np.float32)
    rows["rescuer_count"] = rng.choice(np.asarray(rescuer_counts), n)
    rows["PetID"] = [f"synthetic-{j}" for j in range(n)]
    rows["RescuerID"] = rows.PetID
    return rows, emb, has_photo


def plain(v):
    return None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)


def fixture_records(rows: pd.DataFrame, emb, has_photo, X: pd.DataFrame, probs, standard_probs) -> list:
    """The records tools/predict-parity.mts reads: raw fields, photo vector and expected outputs."""
    out = []
    for j in range(len(rows)):
        expected = {"features": [None if np.isnan(v) else float(v) for v in X.iloc[j].values], "probs": probs[j].tolist(),
                    "standard_probs": standard_probs[j].tolist()}  # the same pet with the standard listing
        out.append({"raw": {c: plain(rows.at[j, c]) for c in RAW_COLS}, "rescuer_count": float(rows.at[j, "rescuer_count"]),
                    "embedding": emb[j].astype(float).tolist() if has_photo[j] else None, "expected": expected})
    return out
