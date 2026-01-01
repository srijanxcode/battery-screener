# 03_eval.py
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

ROOT = os.path.join(os.path.dirname(__file__), "..")
IN_PATH = os.path.join(ROOT, "data", "features.csv")
MODEL_PATH = os.path.join(ROOT, "models", "xgb_fe_model.joblib")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

# Exact features used in training
feature_cols = [
    "mean_atomic_number",
    "mean_electronegativity",
    "mean_atomic_mass",
    "frac_Li",
    "frac_Na",
    "n_elements"
]

def main():
    if not os.path.exists(IN_PATH):
        raise FileNotFoundError("Run featurizer first.")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Run training first.")

    df = pd.read_csv(IN_PATH)
    df = df.dropna(subset=["formation_energy_per_atom"])

    # extract features
    X = df[feature_cols].fillna(0.0)
    y = df["formation_energy_per_atom"].astype(float)

    model = joblib.load(MODEL_PATH)

    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    r2 = r2_score(y, preds)

    print(f"Rows evaluated: {len(df)}")
    print(f"MAE: {mae:.4f} eV/atom")
    print(f"R2: {r2:.4f}")

    # save CSV
    out = df[["formula", "material_id"]].copy()
    out["true_fe"] = y.values
    out["pred_fe"] = preds
    out.to_csv(os.path.join(OUT_DIR, "predictions_vs_true.csv"), index=False)
    print("Saved: results/predictions_vs_true.csv")

    # SHAP if installed
    if HAS_SHAP:
        print("Computing SHAP values...")
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X)

        import matplotlib.pyplot as plt
        shap.summary_plot(shap_vals, X, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "shap_summary.png"), dpi=200)
        plt.close()
        print("Saved: results/shap_summary.png")

    else:
        # fallback: simple importances
        importances = model.feature_importances_
        imp_df = pd.DataFrame({"feature": feature_cols, "importance": importances})
        imp_df = imp_df.sort_values("importance", ascending=False)
        imp_df.to_csv(os.path.join(OUT_DIR, "feature_importances.csv"), index=False)
        print("Saved: results/feature_importances.csv")

if __name__ == "__main__":
    main()
