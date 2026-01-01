# 01c_advanced_features.py
"""
Robust advanced-features extractor for battery screening.

Produces: data/advanced_features.csv
"""
import os
import math
import pandas as pd
from tqdm import tqdm
from mp_api.client import MPRester
from pymatgen.core.structure import Structure

# ------------ CONSTANTS ------------
kB = 8.617333262145e-5  # eV/K
T_REF = 300.0
e_charge = 1.602176634e-19

# ------------ PATHS ------------
ROOT = os.path.join(os.path.dirname(__file__), "..")
MP_DATA = os.path.join(ROOT, "data", "mp_data.csv")
OUT_DIR = os.path.join(ROOT, "data")
OUT_PATH = os.path.join(OUT_DIR, "advanced_features.csv")

# ------------ PARAMETERS ------------
DEFAULT_D0 = 1e-7
ION_CHARGE = 1.0
CARRIER_CONC_PER_CM3 = 1e21
BARRIER_SCALE = 0.5

# ------------ HELPERS ------------
def is_valid_formula(x):
    if isinstance(x, str):
        s = x.strip()
        if s != "" and s.lower() != "nan":
            return True
    return False

def load_api_key():
    key = os.getenv("MP_API_KEY")
    if not key:
        raise RuntimeError("MP_API_KEY not set. Use: setx MP_API_KEY \"your_key\" ")
    return key

def compute_li_connectivity(structure: Structure):
    """Return Li–Li distance, Li–coordination, bottleneck radius."""
    try:
        sites = list(structure.sites)
        li_sites = [s for s in sites if s.specie.symbol == "Li"]
        if len(li_sites) == 0:
            return None, None, None

        # Li-Li distances
        dists = []
        for i in range(len(li_sites)):
            for j in range(i + 1, len(li_sites)):
                d = structure.lattice.get_distance_and_image(li_sites[i].coords, li_sites[j].coords)[0]
                dists.append(d)
        avg_li_li = sum(dists) / len(dists) if dists else None

        # Li coordination: non-Li atoms within 2.8Å
        coord_list = []
        for s in li_sites:
            cnt = 0
            for o in sites:
                if o.specie.symbol == "Li":
                    continue
                try:
                    if structure.distance(s, o) < 2.8:
                        cnt += 1
                except:
                    pass
            coord_list.append(cnt)
        li_coord = sum(coord_list) / len(coord_list) if coord_list else 0

        # bottleneck radius = min distance Li→non-Li / 2
        mins = []
        for s in li_sites:
            ds = []
            for o in sites:
                if o.specie.symbol == "Li":
                    continue
                ds.append(structure.distance(s, o))
            if ds:
                mins.append(min(ds))
        bottleneck = min(mins)/2 if mins else None

        return avg_li_li, li_coord, bottleneck

    except:
        return None, None, None

def estimate_barrier(bottleneck, avg_li_li, li_coord):
    if bottleneck is None or avg_li_li is None:
        return None
    base = 1 / max(0.2, bottleneck)
    conn = 1 / (1 + 0.3 * max(0.1, li_coord))
    Ea = base * conn * BARRIER_SCALE
    Ea = max(0.05, min(2.5, Ea))
    return Ea

def barrier_to_diff(Ea):
    if Ea is None:
        return None
    return DEFAULT_D0 * math.exp(-Ea / (kB * T_REF))

def diff_to_sigma(D):
    if D is None:
        return None
    c = CARRIER_CONC_PER_CM3 * 1e6
    sigma = (e_charge**2 * c * D) / (kB * T_REF)
    return sigma / 100  # S/m → S/cm

def fetch_MP_data(mpr: MPRester, mid):
    """Return (e_above_hull, structure)"""
    try:
        docs = mpr.materials.get_data(mid)
        if not docs:
            return None, None
        doc = docs[0]

        e_above = getattr(doc, "energy_above_hull", None) or getattr(doc, "e_above_hull", None)

        s = getattr(doc, "structure", None)
        struct = None
        if isinstance(s, Structure):
            struct = s
        elif isinstance(s, dict):
            try: struct = Structure.from_dict(s)
            except: struct = None

        return e_above, struct
    except:
        return None, None

# ------------ MAIN ------------
def main():
    if not os.path.exists(MP_DATA):
        raise FileNotFoundError("Run 00_fetch_mp.py first.")

    df = pd.read_csv(MP_DATA)
    api_key = load_api_key()
    mpr = MPRester(api_key)

    rows = []
    print("Computing advanced features...")

    for _, r in tqdm(df.iterrows(), total=len(df)):
        mid = r.get("material_id", None)
        formula = None

        # Find a valid formula
        for col in ["formula", "formula_pretty"]:
            if col in r and is_valid_formula(r[col]):
                formula = r[col].strip()
                break

        out = {
            "material_id": mid,
            "formula": formula,
            "e_above_hull": None,
            "li_migration_barrier_eV": None,
            "li_avg_coord": None,
            "li_avg_li_li_distance_A": None,
            "bottleneck_radius_A": None,
            "diffusion_coefficient_m2_s": None,
            "ionic_conductivity_S_cm": None,
            "electrochem_window_low_V": None,
            "electrochem_window_high_V": None
        }

        struct = None

        if mid:
            e_above, struct = fetch_MP_data(mpr, mid)
            out["e_above_hull"] = e_above

        # If structure found → compute structural properties
        if struct:
            avg_li_li, li_coord, bottleneck = compute_li_connectivity(struct)
            out["li_avg_li_li_distance_A"] = avg_li_li
            out["li_avg_coord"] = li_coord
            out["bottleneck_radius_A"] = bottleneck

            Ea = estimate_barrier(bottleneck, avg_li_li, li_coord)
            out["li_migration_barrier_eV"] = Ea

            D = barrier_to_diff(Ea)
            out["diffusion_coefficient_m2_s"] = D
            out["ionic_conductivity_S_cm"] = diff_to_sigma(D)

        # Fallback: no structure but formula contains Li
        elif is_valid_formula(formula) and "Li" in formula:
            Ea = 0.9
            out["li_migration_barrier_eV"] = Ea
            out["diffusion_coefficient_m2_s"] = barrier_to_diff(Ea)
            out["ionic_conductivity_S_cm"] = diff_to_sigma(out["diffusion_coefficient_m2_s"])

        rows.append(out)

    out_df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)
    print("Saved advanced features to:", OUT_PATH)


if __name__ == "__main__":
    main()
