# 02_train.py
import os
import joblib
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import xgboost as xgb

ROOT = os.path.join(os.path.dirname(__file__), "..")
IN_PATH = os.path.join(ROOT, "data", "features.csv")
MODEL_DIR = os.path.join(ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_fe_model.joblib")

def main():
    if not os.path.exists(IN_PATH):
        raise FileNotFoundError(f"Features not found at {IN_PATH}. Run src/01_featurize.py first.")
    df = pd.read_csv(IN_PATH)
    print(f"Loaded {len(df)} rows from {IN_PATH}")

    # Keep rows with a valid target
    df = df.dropna(subset=["formation_energy_per_atom"])
    print(f"After dropping missing targets: {len(df)} rows")

    feature_cols = [
        "mean_atomic_number",
        "mean_electronegativity",
        "mean_atomic_mass",
        "frac_Li",
        "frac_Na",
        "n_elements"
    ]

    for c in feature_cols:
        if c not in df.columns:
            raise KeyError(f"Expected feature column missing: {c}")

    X = df[feature_cols].fillna(0.0)
    y = df["formation_energy_per_atom"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training XGBoost regressor (no early stopping)...")
    model = xgb.XGBRegressor(
        n_estimators=300,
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
    print(f"Training finished in {t1 - t0:.1f} seconds")

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"Test MAE (formation energy per atom, eV): {mae:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    main()
