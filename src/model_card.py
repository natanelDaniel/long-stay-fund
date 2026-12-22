"""Small JSON of real model numbers for the website's "How it works" page.

Usage: python -P -E model_card.py <train.csv> <adopt_train_dino.npz> <cv.json> <photo_heads.json> <out.json>
"""
import datetime
import json
import sys

import numpy as np
import pandas as pd

train_csv, dino_npz, cv_json, heads_json, out_json = sys.argv[1:6]
df = pd.read_csv(train_csv)
found = np.load(dino_npz)["found"]
cv = json.load(open(cv_json))["multi"]
heads = json.load(open(heads_json))["heads"]
card = {
    "trainedOn": {"listings": int(len(df)), "rescuers": int(df.RescuerID.nunique()), "photos": int(found.sum())},
    "adoptionModel": {"qwk": round(cv["qwk"], 3), "aucLongStay": round(cv["auc_long"], 3),
                      "brierLongStay": round(cv["brier_long"], 4), "brierPrior": round(cv["brier_long_prior"], 4),
                      "daysMae": round(cv["days_mae"], 1), "daysMaePrior": round(cv["days_mae_prior"], 1)},
    "photoModel": {"pawpularityRmse": round(heads["pawpularity"]["cv_rmse"], 2),
                   "pawpularityRmseMeanOnly": round(heads["pawpularity"]["cv_rmse_mean_only"], 2),
                   "flagAuc": {k: round(v["cv_auc"], 3) for k, v in heads.items() if k != "pawpularity"}},
    "longStayShare": round(float((df.AdoptionSpeed == 4).mean()), 3),
    "generated": datetime.date.today().isoformat(),
}
json.dump(card, open(out_json, "w"), indent=1)
print(json.dumps(card["adoptionModel"]), card["trainedOn"])
