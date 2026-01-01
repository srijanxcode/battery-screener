# 02_train_advanced.py
import os
import joblib
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import xgboost as xgb

ROOT = os.path.join(os.path.dirname(__file__), "..")
IN_PATH = os.path.join(ROOT, "data", "features_merged.csv")
MODEL_DIR = os.path.join(ROOT, "models")
FE_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_fe_advanced.joblib")
BG_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_bg_advanced.joblib")

# Candidate features (composition + advanced)
CANDIDATE_FEATURES = [
    # composition features (from earlier featurizer)
    "mean_atomic_number",
    "mean_electronegativity",
    "mean_atomic_mass",
    "frac_Li",
    "frac_Na",
    "n_elements",
    # advanced / structural proxies
    "e_above_hull",
    "bottleneck_radius_A",
    "li_migration_barrier_eV",
    "diffusion_coefficient_m2_s",
    "ionic_conductivity_S_cm",
    "li_avg_coord",
    "li_avg_li_li_distance_A"
]

def choose_features(df, candidates):
    chosen = [c for c in candidates if c in df.columns]
    if not chosen:
        raise RuntimeError("No candidate features found in dataframe.")
    return chosen

def prepare_Xy(df, feature_cols, target_col):
    # drop rows where target is NaN
    df_sub = df.dropna(subset=[target_col]).copy()
    if len(df_sub) == 0:
        return None, None
    X = df_sub[feature_cols].copy()
    # Fill numeric NaNs: use median for stability features, 0 for others
    for col in X.columns:
        if X[col].dtype.kind in "biufc":
            med = X[col].median()
            X[col] = X[col].fillna(med if not np.isnan(med) else 0.0)
        else:
            X[col] = X[col].fillna(0.0)
    y = df_sub[target_col].astype(float)
    return X, y

def train_and_save(X, y, model_path, name="model"):
    os.makedirs(MODEL_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training {name} on {len(X_train)} rows; validating on {len(X_test)} rows")

    model = xgb.XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=6
    )
    t0 = time.time()
    model.fit(X_train, y_train)
    t1 = time.time()
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"{name} training finished in {t1-t0:.1f}s. Test MAE: {mae:.4f} (target units)")
    joblib.dump(model, model_path)
    print(f"Saved {name} to {model_path}")
    return mae

def main():
    if not os.path.exists(IN_PATH):
        raise FileNotFoundError(f"Merged features file not found: {IN_PATH}. Run src/01_merge_features.py first.")
    df = pd.read_csv(IN_PATH)
    print("Loaded merged dataset:", IN_PATH)
    print("Rows:", len(df), "Columns:", len(df.columns))

    # choose available features
    feature_cols = choose_features(df, CANDIDATE_FEATURES)
    print("Using features:", feature_cols)

    # 1) formation energy model
    X_fe, y_fe = prepare_Xy(df, feature_cols, "formation_energy_per_atom")
    if X_fe is None:
        print("No formation energy labels available to train.")
    else:
        mae_fe = train_and_save(X_fe, y_fe, FE_MODEL_PATH, name="formation-energy model")

    # 2) band gap model
    X_bg, y_bg = prepare_Xy(df, feature_cols, "band_gap")
    if X_bg is None:
        print("No band-gap labels available to train.")
    else:
        mae_bg = train_and_save(X_bg, y_bg, BG_MODEL_PATH, name="band-gap model")

    print("All done.")

if __name__ == "__main__":
    main()
