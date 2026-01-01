# 02_train_conductivity.py (starter)
import os, joblib
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import xgboost as xgb

ROOT = os.path.join(os.path.dirname(__file__), "..")
LABELS = os.path.join(ROOT, "data", "conductivity_labels.csv")  # you must create
MODEL_OUT = os.path.join(ROOT, "models", "xgb_logsigma.joblib")

if not os.path.exists(LABELS):
    raise FileNotFoundError("Provide data/conductivity_labels.csv with columns: formula, log10_sigma")

df = pd.read_csv(LABELS)
# TODO: compute features (use features_merged.csv) by merging on formula/mpid
feat_df = pd.read_csv(os.path.join(ROOT,"data","features_merged.csv"))
df = df.merge(feat_df, on="formula", how="left")
# pick feature columns present
feats = [c for c in ["bottleneck_radius_A","li_avg_coord","li_avg_li_li_distance_A","e_above_hull","mean_atomic_number","frac_Li"] if c in df.columns]
X = df[feats].fillna(df[feats].median())
y = df["log10_sigma"].astype(float)

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, n_jobs=6, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred))
print("RMSE (log10 sigma):", rmse)
joblib.dump(model, MODEL_OUT)
print("Saved", MODEL_OUT)
