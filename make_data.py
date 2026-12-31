"""Creates a small house price dataset. Usage: python make_data.py ROWS SEED OUTFILE"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RATE = {"Baner": 0.105, "Kothrud": 0.115, "Hadapsar": 0.080, "Wagholi": 0.060}


def make_houses(rows=1000, seed=42):
    rng = np.random.default_rng(seed)
    area = rng.normal(1000, 250, rows).clip(400, 2000).round()
    bedrooms = (area / 450 + rng.normal(0, 0.4, rows)).round().clip(1, 5).astype(int)
    age = rng.integers(0, 30, rows)
    location = rng.choice(list(RATE), rows, p=[0.25, 0.20, 0.30, 0.25])
    rate = np.array([RATE[name] for name in location])
    price = area * rate + 4 * bedrooms - 0.6 * age + rng.normal(0, 6, rows)
    return pd.DataFrame({
        "area": area, "bedrooms": bedrooms, "age": age,
        "location": location, "price_lakh": price.clip(10).round(2),
    })


if __name__ == "__main__":
    rows, seed, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    out.parent.mkdir(parents=True, exist_ok=True)
    make_houses(rows, seed).to_csv(out, index=False)
    print(f"Saved {rows} rows to {out.as_posix()}")
