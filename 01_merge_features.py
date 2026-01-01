import os
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
F1 = os.path.join(ROOT, "data", "features.csv")
F2 = os.path.join(ROOT, "data", "advanced_features.csv")
OUT = os.path.join(ROOT, "data", "features_merged.csv")

df1 = pd.read_csv(F1)
df2 = pd.read_csv(F2)

# Prefer merge on material_id if both datasets have it
if "material_id" in df1.columns and "material_id" in df2.columns:
    df = pd.merge(df1, df2, on="material_id", how="left")
else:
    # fallback to formula merge
    df = pd.merge(df1, df2, on="formula", how="left")

df.to_csv(OUT, index=False)
print("Saved merged dataset to:", OUT)
print("Rows:", len(df))
print("Columns:", len(df.columns))
