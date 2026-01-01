# 02_train_bandgap.py
import os, joblib, time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import xgboost as xgb

ROOT = os.path.join(os.path.dirname(__file__), "..")
IN_PATH = os.path.join(ROOT, "data", "features.csv")
MODEL_DIR = os.path.join(ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_bandgap_model.joblib")

def main():
    if not os.path.exists(IN_PATH):
        raise FileNotFoundError("features.csv not found. Run src/01_featurize.py first.")
    df = pd.read_csv(IN_PATH)
    df = df.dropna(subset=["band_gap"])
    print(f"Rows with band_gap available: {len(df)}")
    if len(df) < 50:
        print("Not enough band gap labels to train a reliable model; consider collecting more.")
    feat_cols = [
        "mean_atomic_number",
        "mean_electronegativity",
        "mean_atomic_mass",
        "frac_Li",
        "frac_Na",
        "n_elements"
    ]
    X = df[feat_cols].fillna(0.0)
    y = df["band_gap"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, n_jobs=6, random_state=42)
    t0 = time.time()
    model.fit(X_train, y_train)
    t1 = time.time()
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"Training finished in {t1-t0:.1f}s. Test MAE (band gap, eV): {mae:.3f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Saved bandgap model to:", MODEL_PATH)

if __name__ == "__main__":
    main()
