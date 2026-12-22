"""Quick look at the PetFinder adoption training table. Usage: python -I eda_quick.py <train.csv>"""
import sys

import pandas as pd

df = pd.read_csv(sys.argv[1])
print("shape", df.shape)
print("columns", list(df.columns))
print("\nAdoptionSpeed share (0 same day, 1 1-7d, 2 8-30d, 3 31-90d, 4 >100d not adopted):")
print(df.AdoptionSpeed.value_counts(normalize=True).sort_index().round(3).to_string())
print("\nType (1 dog, 2 cat):", df.Type.value_counts().to_dict())
print("AdoptionSpeed mean by Type:", df.groupby("Type").AdoptionSpeed.mean().round(2).to_dict())
r = df.RescuerID.value_counts()
print(f"\nrescuers {len(r)}; top-1 share {r.iloc[0]/len(df):.3f}; top-10 share {r.iloc[:10].sum()/len(df):.3f}; rescuers with 1 pet {(r==1).sum()}")
print("\nAge months quantiles:", df.Age.quantile([.1, .25, .5, .75, .9]).to_dict())
print("Fee>0 share:", round((df.Fee > 0).mean(), 3), "median fee when >0:", df.loc[df.Fee > 0, "Fee"].median())
print("Quantity>1 share:", round((df.Quantity > 1).mean(), 3))
print("PhotoAmt quantiles:", df.PhotoAmt.quantile([.1, .5, .9]).to_dict(), "no photo share", round((df.PhotoAmt == 0).mean(), 3))
desc_len = df.Description.fillna("").str.split().str.len()
print("Description words quantiles:", desc_len.quantile([.1, .5, .9]).to_dict())
print("\nState counts (top 5):", df.State.value_counts().head(5).to_dict())
for col in ["Vaccinated", "Dewormed", "Sterilized", "Health", "MaturitySize", "FurLength"]:
    print(f"{col}: mean speed by value", df.groupby(col).AdoptionSpeed.mean().round(2).to_dict())
print("\nmean speed by PhotoAmt==0:", df.groupby(df.PhotoAmt == 0).AdoptionSpeed.mean().round(2).to_dict())
print("mean speed by age bucket:", df.groupby(pd.cut(df.Age, [-1, 2, 6, 12, 36, 300])).AdoptionSpeed.mean().round(2).to_dict())
