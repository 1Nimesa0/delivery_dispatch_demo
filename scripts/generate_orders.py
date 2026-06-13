# -*- coding: utf-8 -*-
"""Generate simulated historical order coordinates for Dong Da district."""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

CLUSTERS = [
    (21.0127, 105.8199, 0.004),
    (21.0185, 105.8280, 0.003),
    (21.0150, 105.8350, 0.003),
    (21.0080, 105.8250, 0.003),
    (21.0220, 105.8180, 0.0025),
]

OUTLIER_COUNT = 5

rows = []
oid = 1
for cx, cy, spread in CLUSTERS:
    n = 18 if spread >= 0.003 else 12
    for _ in range(n):
        rows.append({
            "order_id": f"ORD-{oid:04d}",
            "lat": cx + RNG.normal(0, spread),
            "lon": cy + RNG.normal(0, spread),
        })
        oid += 1

for _ in range(OUTLIER_COUNT):
    rows.append({
        "order_id": f"ORD-{oid:04d}",
        "lat": 21.05 + RNG.uniform(-0.01, 0.01),
        "lon": 105.87 + RNG.uniform(-0.01, 0.01),
    })
    oid += 1

df = pd.DataFrame(rows)
out = Path(__file__).resolve().parent.parent / "data" / "orders.csv"
df.to_csv(out, index=False)
print(f"Wrote {len(df)} orders -> {out}")
