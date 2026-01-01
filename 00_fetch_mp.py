# 00_fetch_mp.py
# Safer Materials Project fetch: query per-element and combine results (avoids "0 results" when using AND)
import os
import pandas as pd
from mp_api.client import MPRester

TARGET_ELEMENTS = ["Li", "Na", "O", "S", "P", "Cl"]  # we'll query each individually
MAX_PER_ELEMENT = 2000  # safety cap per element (adjust if you want more)

def load_api_key():
    key = os.getenv("MP_API_KEY")
    if key is None or key.strip() == "":
        raise Exception('MP_API_KEY not found. Set it in CMD (setx MP_API_KEY "your_key_here") and open a new terminal.')
    return key

def fetch_for_element(mpr, element):
    # request summary documents containing this single element
    docs = mpr.materials.summary.search(
        elements=[element],
        num_elements=(1, 6),   # materials with 1..6 unique elements
        fields=[
            "material_id",
            "formula_pretty",
            "formation_energy_per_atom",
            "band_gap",
            "density",
        ],
        # page_size param can be used if supported; mp-api returns an iterator
    )
    rows = []
    count = 0
    for d in docs:
        if count >= MAX_PER_ELEMENT:
            break
        rows.append({
            "material_id": d.material_id,
            "formula": d.formula_pretty,
            "formation_energy_per_atom": d.formation_energy_per_atom,
            "band_gap": d.band_gap,
            "density": d.density
        })
        count += 1
    return rows

def main():
    api_key = load_api_key()
    mpr = MPRester(api_key)

    print("Fetching Materials Project summary documents (one query per element)...")
    all_rows = []
    seen_ids = set()

    for el in TARGET_ELEMENTS:
        print(f" -> querying element: {el}")
        rows = fetch_for_element(mpr, el)
        print(f"    got {len(rows)} entries for {el}")
        for r in rows:
            if r["material_id"] not in seen_ids:
                seen_ids.add(r["material_id"])
                all_rows.append(r)

    # fallback: if still zero, do a very broad search for Li only (or remove filters)
    if len(all_rows) == 0:
        print("No entries found with per-element queries — trying a very broad Li query as fallback.")
        rows = fetch_for_element(mpr, "Li")
        for r in rows:
            if r["material_id"] not in seen_ids:
                seen_ids.add(r["material_id"])
                all_rows.append(r)

    df = pd.DataFrame(all_rows)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "mp_data.csv")

    df.to_csv(out_path, index=False)
    print(f"Saved data to {out_path}")
    print("Total unique entries collected:", len(df))

if __name__ == "__main__":
    main()
