# 01_featurize.py
# Simple composition featurizer for Materials Project CSV
# Output: ../data/features.csv

import os
import pandas as pd
from pymatgen.core import Composition
from pymatgen.core.periodic_table import Element
from tqdm import tqdm

IN_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "mp_data.csv")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "features.csv")

def comp_features(formula):
    """
    Given a formula string, return a dict of features.
    Uses pymatgen Composition + Element properties.
    """
    c = Composition(formula)
    el_amt = c.get_el_amt_dict()  # {symbol: amount}
    total = sum(el_amt.values()) if el_amt else 0.0
    # aggregated features
    mean_Z = 0.0
    mean_X = 0.0
    mean_mass = 0.0
    frac_Li = 0.0
    frac_Na = 0.0
    n_elements = len(el_amt)

    for sym, amt in el_amt.items():
        frac = amt / total if total > 0 else 0.0
        try:
            E = Element(sym)
            mean_Z += E.Z * frac
            mean_X += (E.X if E.X is not None else 0.0) * frac
            mean_mass += (E.atomic_mass if E.atomic_mass is not None else 0.0) * frac
        except Exception:
            # unknown element (very rare) - skip
            continue
        if sym == "Li":
            frac_Li = frac_Li + frac
        if sym == "Na":
            frac_Na = frac_Na + frac

    return {
        "formula": formula,
        "mean_atomic_number": mean_Z,
        "mean_electronegativity": mean_X,
        "mean_atomic_mass": mean_mass,
        "frac_Li": frac_Li,
        "frac_Na": frac_Na,
        "n_elements": n_elements
    }

def main():
    if not os.path.exists(IN_PATH):
        raise FileNotFoundError(f"Input file not found: {IN_PATH}\nRun src/00_fetch_mp.py first.")
    df = pd.read_csv(IN_PATH)
    print(f"Loaded {len(df)} rows from {IN_PATH}")

    rows = []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="Featurizing"):
        try:
            feats = comp_features(r["formula"])
            # preserve targets if present
            feats["material_id"] = r.get("material_id", None)
            feats["formation_energy_per_atom"] = r.get("formation_energy_per_atom", None)
            feats["band_gap"] = r.get("band_gap", None)
            feats["density"] = r.get("density", None)
            rows.append(feats)
        except Exception as e:
            # skip bad rows but log minimal info
            print("skip:", r.get("formula", "unknown"), "->", e)

    feat_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    feat_df.to_csv(OUT_PATH, index=False)
    print(f"Saved features to {OUT_PATH}  (rows: {len(feat_df)})")

if __name__ == "__main__":
    main()
