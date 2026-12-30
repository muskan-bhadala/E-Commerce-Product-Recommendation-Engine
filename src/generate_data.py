from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

def generate(seed=42, users=80, items=60):
    RAW.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    categories = ["Electronics", "Home", "Fashion", "Books", "Sports"]
    brands = ["Nova", "Urban", "Aster", "Peak", "Cove"]
    catalog = []
    for j in range(1, items + 1):
        cat = categories[(j - 1) % len(categories)]
        catalog.append({
            "item_id": f"I{j:03d}", "title": f"{cat} product {j}",
            "category": cat, "brand": brands[(j - 1) % len(brands)],
            "price": round(float(rng.uniform(8, 250)), 2),
            "desc_text": f"Useful {cat.lower()} item with quality features",
            "tags": f"{cat.lower()} useful quality"
        })
    items_df = pd.DataFrame(catalog)
    rows = []
    start = pd.Timestamp("2026-01-01")
    for u in range(1, users + 1):
        uid = f"U{u:03d}"
        preferred_cat = categories[(u - 1) % len(categories)]
        preferred = items_df[items_df.category == preferred_cat].item_id.tolist()
        for _ in range(int(rng.integers(18, 36))):
            iid = rng.choice(preferred if rng.random() < .68 else items_df.item_id.tolist())
            event = rng.choice(["view", "cart", "purchase"], p=[.70, .20, .10])
            ts = start + pd.Timedelta(days=int(rng.integers(0, 60)), minutes=int(rng.integers(0, 1440)))
            rows.append({"user_id": uid, "item_id": iid, "event": event, "ts": ts})
    events_df = pd.DataFrame(rows).sort_values("ts")
    items_df.to_csv(RAW / "items.csv", index=False)
    events_df.to_csv(RAW / "events.csv", index=False)
    print(f"Generated {len(events_df)} events and {len(items_df)} catalog items in {RAW}")
if __name__ == "__main__":
    generate()
