# app_streamlit.py (advanced, uses merged features & advanced models)
import os
import streamlit as st
import pandas as pd
import joblib
import math
from mp_api.client import MPRester
from pymatgen.core import Composition, Structure
from pymatgen.core.periodic_table import Element

ROOT = os.path.join(os.path.dirname(__file__), "..")
FE_MODEL_ADV = os.path.join(ROOT, "models", "xgb_fe_advanced.joblib")
BG_MODEL_ADV = os.path.join(ROOT, "models", "xgb_bg_advanced.joblib")
FE_MODEL_OLD = os.path.join(ROOT, "models", "xgb_fe_model.joblib")  # fallback
BG_MODEL_OLD = os.path.join(ROOT, "models", "xgb_bandgap_model.joblib")  # fallback

# ---------------------------
# Small helpers (copied from featurizer)
# ---------------------------
kB = 8.617333262145e-5
T_REF = 300.0
e_charge = 1.602176634e-19
DEFAULT_D0 = 1e-7
CARRIER_CONC_PER_CM3 = 1e21
BARRIER_SCALE = 0.5

def safe_is_valid_formula(x):
    return isinstance(x, str) and x.strip() != "" and x.strip().lower() != "nan"

def compute_li_connectivity_and_bottleneck_structure(struct: Structure):
    sites = list(struct.sites)
    li_sites = [s for s in sites if getattr(s.specie, "symbol", None) == "Li"]
    if len(li_sites) == 0:
        return None
    # avg Li-Li
    dists = []
    for i in range(len(li_sites)):
        for j in range(i+1, len(li_sites)):
            d = struct.lattice.get_distance_and_image(li_sites[i].coords, li_sites[j].coords)[0]
            dists.append(d)
    avg_li_li = sum(dists)/len(dists) if dists else None
    # li coordination
    coord_counts = []
    for s in li_sites:
        cnt = 0
        for other in sites:
            if getattr(other.specie, "symbol", None) == "Li": continue
            try:
                if struct.distance(s, other) < 2.8:
                    cnt += 1
            except: pass
        coord_counts.append(cnt)
    li_coord = sum(coord_counts)/len(coord_counts) if coord_counts else 0.0
    # bottleneck radius ~ min Li->non-Li /2
    min_frm = []
    for s in li_sites:
        ds = []
        for o in sites:
            if getattr(o.specie, "symbol", None) == "Li": continue
            try:
                ds.append(struct.distance(s, o))
            except: pass
        if ds: min_frm.append(min(ds))
    bottleneck = (min(min_frm)/2.0) if min_frm else None
    return {"avg_li_li": avg_li_li, "li_coord": li_coord, "bottleneck_radius": bottleneck}

def estimate_migration_barrier(bottleneck_radius, avg_li_li, li_coord):
    if bottleneck_radius is None or avg_li_li is None:
        return None
    base = 1.0 / max(0.2, bottleneck_radius)
    conn_mod = 1.0 / (1.0 + 0.3 * max(0.1, li_coord))
    Ea = base * conn_mod * BARRIER_SCALE
    Ea = float(max(0.05, min(2.5, Ea)))
    return Ea

def barrier_to_diffusion(Ea_eV, D0=DEFAULT_D0, T=T_REF):
    if Ea_eV is None: return None
    return D0 * math.exp(-Ea_eV / (kB * T))

def diffusion_to_conductivity(D_m2_s, conc_per_cm3=CARRIER_CONC_PER_CM3, z=1.0, T=T_REF):
    if D_m2_s is None: return None
    c_m3 = conc_per_cm3 * 1e6
    sigma = (z**2) * (e_charge**2) * c_m3 * D_m2_s / (kB * T)
    return sigma / 100.0  # S/cm

# ---------------------------
# Scoring helpers
# ---------------------------
def score_from_fe(fe):
    # map -8..0 eV -> 1..0
    val = (-fe) / 8.0
    return float(max(0.0, min(1.0, val)))

def score_from_bg(bg):
    if bg is None or (isinstance(bg, float) and math.isnan(bg)): return None
    val = bg / 6.0
    return float(max(0.0, min(1.0, val)))

def score_from_sigma(sigma):
    if sigma is None: return None
    # typical good electrolytes >1e-3 S/cm; map log scale
    try:
        s = float(sigma)
        if s <= 0: return 0.0
        # log10 mapping: -8 .. -2 => 0..1 (tunable)
        v = math.log10(s)
        # map v from -8..-2 to 0..1
        val = (v + 8) / 6.0
        return float(max(0.0, min(1.0, val)))
    except:
        return None

def score_from_barrier(Ea):
    if Ea is None: return None
    # lower barrier better: map 2.5..0.05 eV -> 0..1
    val = (2.5 - Ea) / (2.5 - 0.05)
    return float(max(0.0, min(1.0, val)))

def safety_penalty_for_elements(elist):
    bad = {"F","Cl","Br","I","Hg","Pb","As"}
    penalty = 0.0
    for e in elist:
        if e in bad: penalty += 0.15
    return float(min(0.5, penalty))

# small family heuristic (LGPS)
def family_whitelist_bonus(formula):
    if not safe_is_valid_formula(formula): return 0.0, None
    f = formula.replace(" ", "")
    if f == "Li10GeP2S12": return 0.35, "LGPS"
    if ("Li" in f and "P" in f and "S" in f and ("Ge" in f or "Si" in f)):
        return 0.25, "LGPS-like"
    return 0.0, None

# ---------------------------
# Load models (cached)
# ---------------------------
@st.cache_resource
def load_models():
    models = {}
    # formation energy model
    if os.path.exists(FE_MODEL_ADV):
        models['fe'] = joblib.load(FE_MODEL_ADV)
    elif os.path.exists(FE_MODEL_OLD):
        models['fe'] = joblib.load(FE_MODEL_OLD)
    else:
        models['fe'] = None
    # band gap model
    if os.path.exists(BG_MODEL_ADV):
        models['bg'] = joblib.load(BG_MODEL_ADV)
    elif os.path.exists(BG_MODEL_OLD):
        models['bg'] = joblib.load(BG_MODEL_OLD)
    else:
        models['bg'] = None
    return models

# ---------------------------
# UI
# ---------------------------
st.set_page_config(page_title="Battery Feasibility (advanced)", layout="wide")
st.title("Battery Material Feasibility — Advanced (structure-aware proxies)")

st.sidebar.header("Scoring weights (tune to preference)")
w_fe = st.sidebar.slider("Formation-energy weight", 0.0, 1.0, 0.45, 0.05)
w_bg = st.sidebar.slider("Band-gap weight", 0.0, 1.0, 0.15, 0.05)
w_sigma = st.sidebar.slider("Ionic-conductivity weight", 0.0, 1.0, 0.20, 0.05)
w_bar = st.sidebar.slider("Migration-barrier weight", 0.0, 1.0, 0.10, 0.05)
w_bonus = st.sidebar.slider("Family/Presence bonus weight", 0.0, 1.0, 0.05, 0.05)
w_pen = st.sidebar.slider("Penalty weight", 0.0, 1.0, 0.05, 0.05)

# normalize
w_total = w_fe + w_bg + w_sigma + w_bar + w_bonus + w_pen
if w_total <= 0.0:
    weights = {"fe": 0.5, "bg": 0.25, "sigma": 0.15, "bar": 0.05, "bonus": 0.05, "penalty": 0.0}
else:
    weights = {"fe": w_fe/w_total, "bg": w_bg/w_total, "sigma": w_sigma/w_total, "bar": w_bar/w_total, "bonus": w_bonus/w_total, "penalty": w_pen/w_total}

models = load_models()
if models['fe'] is None:
    st.error("No formation-energy model found. Run training script first.")
    st.stop()

col1, col2 = st.columns([2,1])
with col1:
    formula = st.text_input("Enter chemical formula (case-sensitive):", "Li10GeP2S12")
    if st.button("Evaluate"):
        try:
            # Attempt MP lookup
            mp_key = os.getenv("MP_API_KEY")
            mp_struct = None
            mp_e_above = None
            mp_entry_id = None
            if mp_key:
                try:
                    mpr = MPRester(mp_key)
                    # search by formula (exact)
                    docs = mpr.materials.search(formula=formula)
                    docs = list(docs)
                    if len(docs) > 0:
                        # take first
                        doc = docs[0]
                        mp_entry_id = getattr(doc, "material_id", None)
                        # try fetching full data (structure + e_above_hull)
                        try:
                            full = mpr.materials.get_data(mp_entry_id)
                            if full:
                                docf = full[0]
                                mp_e_above = getattr(docf, "energy_above_hull", None) or getattr(docf, "e_above_hull", None)
                                s = getattr(docf, "structure", None)
                                if isinstance(s, Structure):
                                    mp_struct = s
                                elif isinstance(s, dict):
                                    try: mp_struct = Structure.from_dict(s)
                                    except: mp_struct = None
                        except Exception:
                            mp_struct = None
                except Exception:
                    mp_struct = None

            # featurize input
            # composition-based baseline features (mean Z, mean X, mean mass, frac Li/Na, n_elements)
            comp = Composition(formula)
            el_amt = comp.get_el_amt_dict()
            total = sum(el_amt.values()) if el_amt else 0.0
            mean_Z = mean_X = mean_mass = 0.0
            frac_Li = frac_Na = 0.0
            for sym, amt in el_amt.items():
                frac = amt/total if total>0 else 0.0
                try:
                    E = Element(sym)
                    mean_Z += (E.Z if E.Z is not None else 0.0) * frac
                    mean_X += (E.X if E.X is not None else 0.0) * frac
                    mean_mass += (E.atomic_mass if E.atomic_mass is not None else 0.0) * frac
                except:
                    pass
                if sym == "Li": frac_Li += frac
                if sym == "Na": frac_Na += frac
            n_elements = len(el_amt)

            # assemble feature vector (match columns used in training)
            X = pd.DataFrame([{
                "mean_atomic_number": mean_Z,
                "mean_electronegativity": mean_X,
                "mean_atomic_mass": mean_mass,
                "frac_Li": frac_Li,
                "frac_Na": frac_Na,
                "n_elements": n_elements,
                # placeholders; may be overwritten by structure proxies
                "e_above_hull": None,
                "bottleneck_radius_A": None,
                "li_migration_barrier_eV": None,
                "diffusion_coefficient_m2_s": None,
                "ionic_conductivity_S_cm": None,
                "li_avg_coord": None,
                "li_avg_li_li_distance_A": None
            }])

            # if MP structure available, compute advanced proxies and fill them
            family_bonus_val, family_tag = family_whitelist_bonus(formula)
            if mp_struct is not None:
                sc = compute_li_connectivity_and_bottleneck_structure(mp_struct)
                if sc:
                    mean_li_li = sc.get("avg_li_li")
                    li_coord = sc.get("li_coord")
                    bott = sc.get("bottleneck_radius")
                    Ea = estimate_migration_barrier(bott, mean_li_li, li_coord)
                    D = barrier_to_diffusion(Ea)
                    sigma = diffusion_to_conductivity(D)

                    X.loc[0, "e_above_hull"] = float(mp_e_above) if mp_e_above is not None else None
                    X.loc[0, "bottleneck_radius_A"] = bott
                    X.loc[0, "li_migration_barrier_eV"] = Ea
                    X.loc[0, "diffusion_coefficient_m2_s"] = D
                    X.loc[0, "ionic_conductivity_S_cm"] = sigma
                    X.loc[0, "li_avg_coord"] = li_coord
                    X.loc[0, "li_avg_li_li_distance_A"] = mean_li_li

            else:
                # no structure: use composition-based conservative proxies if Li present
                if "Li" in formula:
                    Ea = 0.9
                    D = barrier_to_diffusion(Ea)
                    sigma = diffusion_to_conductivity(D)
                    X.loc[0, "li_migration_barrier_eV"] = Ea
                    X.loc[0, "diffusion_coefficient_m2_s"] = D
                    X.loc[0, "ionic_conductivity_S_cm"] = sigma

            # Fill NaNs with zeros/medians for model input (models were trained to handle missing values)
            X_in = X.fillna(0.0)

            # predict formation energy
            pred_fe = float(models['fe'].predict(X_in)[0])
            s_fe = score_from_fe(pred_fe)

            # predict band gap if model available
            pred_bg = None
            s_bg = None
            if models.get('bg') is not None:
                try:
                    pred_bg = float(models['bg'].predict(X_in)[0])
                    s_bg = score_from_bg(pred_bg)
                except:
                    pred_bg = None
                    s_bg = None

            # use ionic conductivity proxy
            sigma_val = X.loc[0, "ionic_conductivity_S_cm"]
            s_sigma = score_from_sigma(sigma_val)

            # migration barrier score
            Ea_val = X.loc[0, "li_migration_barrier_eV"]
            s_bar = score_from_barrier(Ea_val)

            # safety penalty
            elements_list = list(el_amt.keys())
            penalty = safety_penalty_for_elements(elements_list)

            # family bonus (LGPS etc)
            fam_bonus = family_bonus_val

            # aggregate with weights (if a component is None, treat its score as 0 but scale remains)
            raw = weights['fe'] * (s_fe if s_fe is not None else 0.0) \
                  + weights['bg'] * (s_bg if s_bg is not None else 0.0) \
                  + weights['sigma'] * (s_sigma if s_sigma is not None else 0.0) \
                  + weights['bar'] * (s_bar if s_bar is not None else 0.0) \
                  + weights['bonus'] * fam_bonus
            raw = raw - weights['penalty'] * penalty
            final_score = float(max(0.0, min(1.0, raw)))
            score100 = round(final_score * 100, 1)
            # category
            if score100 >= 85: category = "Excellent candidate ✅"
            elif score100 >= 65: category = "Good candidate 👍"
            elif score100 >= 40: category = "Borderline – needs checks ⚠️"
            else: category = "Poor candidate — not recommended ❌"

            # Explanation
            expl = []
            expl.append(f"Predicted formation energy: {pred_fe:.3f} eV/atom.")
            if pred_bg is not None: expl.append(f"Predicted band gap: {pred_bg:.2f} eV.")
            if sigma_val is not None: expl.append(f"Estimated ionic conductivity (proxy): {sigma_val:.2e} S/cm.")
            if Ea_val is not None: expl.append(f"Estimated Li migration barrier (proxy): {Ea_val:.3f} eV.")
            if fam_bonus > 0: expl.append(f"Family heuristic: {family_tag}.")
            if penalty > 0: expl.append("Safety penalty applied for potentially hazardous elements.")
            expl_text = " ".join(expl)

            # show results
            st.header(f"Feasibility score: {score100} / 100")
            st.subheader(category)
            st.write(expl_text)

            st.markdown("**Raw values & features used**")
            df_show = pd.DataFrame({
                "feature": ["pred_FE (eV/atom)", "pred_BG (eV)", "ionic_sigma (S/cm)", "Li_mig_barrier (eV)", "e_above_hull", "frac_Li"],
                "value": [round(pred_fe,4), round(pred_bg,4) if pred_bg is not None else "N/A",
                          f"{sigma_val:.2e}" if sigma_val is not None else "N/A",
                          round(Ea_val,4) if Ea_val is not None else "N/A",
                          X.loc[0, "e_above_hull"] if X.loc[0, "e_above_hull"] is not None else "N/A",
                          round(frac_Li,3)]
            })
            st.table(df_show)

        except Exception as e:
            st.error("Error during evaluation: " + str(e))

with col2:
    st.markdown("## How this score is built (quick)")
    st.markdown("""
- **Formation energy**: primary indicator of chemical stability (more negative = better).
- **Ionic conductivity (proxy)**: higher values favor electrolytes.
- **Migration barrier**: lower barriers indicate faster Li-ion motion.
- **Band gap**: helps check electronic insulation (useful for electrolytes).
- **Safety penalty**: penalizes problematic elements (F, Cl, Br, I, Hg, Pb, As).
- **Family heuristic**: catches known electrolyte chemistries (LGPS, Li-P-S families).
""")
    st.markdown("### Notes")
    st.markdown("- This tool uses **structure-derived proxies** when a matching Materials Project entry exists; otherwise uses composition-level proxies.")
    st.markdown("- Proxies (conductivity, barrier) are heuristic estimates — validate top candidates with DFT or experiments.")
    st.markdown("- Tweak sidebar sliders to change how the score weights components.")

st.markdown("---")
st.caption("Models: formation-energy & band-gap trained on merged features (composition + structural proxies).")
