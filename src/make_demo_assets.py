"""Labels and demo pets for the website.

Usage: python -P -E make_demo_assets.py <adoption_dir> <web_public_dir> [predictions.csv]

- labels.json: the names the listing form offers (id -> name): breeds named in at least
  MIN_BREED_LISTINGS training listings plus the form's default breeds, the colours, and the states
  that have listings. The live demo serves this file, so it holds only this limited part of the
  competition's label files.
- demo/pets.json + demo/photos/*.webp: single-pet listings from the original competition's
  test set (never used for training), first photo resized to 480 px.
- With predictions.csv (PetID, pLongStay, expectedDays, careGoalRM, needScore, reasons), e.g.
  notebook_out/demo_predictions.csv from a local run of notebook/long_stay_fund.py, the real
  model outputs are filled in; without it, random placeholder predictions marked mock are used
  and a WARNING is printed.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image

_LINK = re.compile(r"https?://\S+|www\.\S+|\b(?:facebook|fb|instagram|wa)\.(?:com|me)/\S*", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?:\+?60[\s-]?|\b0)1\d[\s-]?\d{3,4}[\s-]?\d{3,4}\b|\b\d{2,4}[\s-]\d{3,4}[\s-]\d{4}\b")


def scrub(text):
    """Remove links, emails and phone numbers that rescuers sometimes put in descriptions."""
    text = _PHONE.sub("[number removed]", _EMAIL.sub("[email removed]", _LINK.sub("[link removed]", text)))
    return re.sub(r"\s+", " ", text).strip()


adopt_dir, public_dir = sys.argv[1:3]
pred_csv = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(os.path.join(public_dir, "models"), exist_ok=True)
os.makedirs(os.path.join(public_dir, "demo", "photos"), exist_ok=True)

breeds = pd.read_csv(os.path.join(adopt_dir, "breed_labels.csv"))
colors = pd.read_csv(os.path.join(adopt_dir, "color_labels.csv"))
states = pd.read_csv(os.path.join(adopt_dir, "state_labels.csv"))
MIN_BREED_LISTINGS = 20  # 54 breeds, 97% of the breeds named in training listings
FORM_DEFAULT_BREEDS = {307, 266}  # Mixed Breed (dog), Domestic Short Hair (cat): web/src/pages/ListPet.tsx
train = pd.read_csv(os.path.join(adopt_dir, "train", "train.csv"), usecols=["Breed1", "Breed2", "State"])
named = pd.concat([train.Breed1, train.Breed2]).value_counts()
form_breeds = set(named[named >= MIN_BREED_LISTINGS].index) | FORM_DEFAULT_BREEDS
labels = {
    "breeds": [{"id": int(r.BreedID), "type": int(r.Type), "name": r.BreedName}
               for r in breeds.itertuples() if r.BreedID in form_breeds],
    "colors": [{"id": int(r.ColorID), "name": r.ColorName} for r in colors.itertuples()],
    "states": [{"id": int(r.StateID), "name": r.StateName}
               for r in states.itertuples() if r.StateID in set(train.State)],
}
with open(os.path.join(public_dir, "models", "labels.json"), "w", encoding="utf-8") as fh:
    json.dump(labels, fh, ensure_ascii=False)

bname = dict(zip(breeds.BreedID, breeds.BreedName))
sname = dict(zip(states.StateID, states.StateName))
YN = {1: "Yes", 2: "No", 3: "Not sure"}
GENDER = {1: "Male", 2: "Female", 3: "Mixed"}

test = pd.read_csv(os.path.join(adopt_dir, "test", "test.csv"))
words = test.Description.fillna("").str.split().str.len()
pool = test[(test.Quantity == 1) & (test.PhotoAmt >= 1) & test.Name.notna() & (words >= 20)
            & ~test.Name.fillna("").str.lower().str.contains("no name|unknown|not named")]
if pred_csv:
    preds = pd.read_csv(pred_csv)
    pool = pool.merge(preds, on="PetID")
    # Keep a feed that is mostly pets who need help, plus some quick adopters for contrast.
    pool = pd.concat([pool.nlargest(90, "needScore"), pool.nsmallest(400, "needScore").sample(30, random_state=1)])
else:
    pool = pool.sample(120, random_state=1)
    rng = np.random.default_rng(1)
    pool["pLongStay"] = rng.uniform(0.05, 0.9, len(pool))
    pool["expectedDays"] = 20 + 70 * pool.pLongStay
    pool["careGoalRM"] = (pool.expectedDays * 3.3).round()
    pool["needScore"] = pool.pLongStay
    pool["reasons"] = "MOCK"

pets = []
for r in pool.itertuples():
    src = os.path.join(adopt_dir, "test_images", f"{r.PetID}-1.jpg")
    dst_rel = f"demo/photos/{r.PetID}.webp"
    try:
        im = Image.open(src).convert("RGB")
    except OSError:
        continue
    im.thumbnail((480, 480), Image.LANCZOS)
    im.save(os.path.join(public_dir, dst_rel), "WEBP", quality=80)
    breed = bname.get(r.Breed1, "Mixed Breed")
    if r.Breed2 and r.Breed2 != r.Breed1 and r.Breed2 in bname:
        breed += " / " + bname[r.Breed2]
    pets.append({
        "id": r.PetID, "name": str(r.Name).strip(), "type": int(r.Type), "ageMonths": int(r.Age),
        "breed": breed, "gender": GENDER.get(r.Gender, ""), "state": sname.get(r.State, ""),
        "description": scrub(str(r.Description)), "photo": dst_rel, "photoCount": int(r.PhotoAmt),
        "fee": int(r.Fee), "vaccinated": YN.get(r.Vaccinated, ""), "sterilized": YN.get(r.Sterilized, ""),
        "quantity": int(r.Quantity), "pLongStay": round(float(r.pLongStay), 4),
        "expectedDays": round(float(r.expectedDays), 1), "careGoalRM": int(r.careGoalRM),
        "needScore": round(float(r.needScore), 4),
        "reasons": ([] if pd.isna(r.reasons) or r.reasons == "MOCK" or r.pLongStay < 0.3
                    else [s for s in str(r.reasons).split("|") if s]),
    })
with open(os.path.join(public_dir, "demo", "pets.json"), "w", encoding="utf-8") as fh:
    json.dump(pets, fh, ensure_ascii=False)
print(f"labels: {len(labels['breeds'])} breeds, {len(labels['colors'])} colours, {len(labels['states'])} states; "
      f"demo pets: {len(pets)} ({'real' if pred_csv else 'mock'} predictions)")
if not pred_csv:
    print("WARNING: no predictions.csv given, so the demo pets got RANDOM PLACEHOLDER predictions, not model outputs. "
          "Pass the notebook's demo_predictions.csv as the third argument.", file=sys.stderr)
