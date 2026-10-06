"""Generate synthetic customer and referral data for the D2C beauty segmentation demo.

Two CSVs under data/:
  customers.csv  - 1,200 customers with 8 behavioral features built from four
                   latent personas (plus noise), and a hidden persona label used
                   only for post-hoc validation (dropped from the CSV).
  referrals.csv  - 1,600 referral edges (referrer -> referred); referrals are
                   homophilic (within persona) and a few customers are hubs.

Seed 42.
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N_CUSTOMERS = 1200
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

PERSONAS = {
    "loyal_premium":     dict(share=0.20, annual_spend=620, purchases=14, recency=25,
                              new_product_adoption=0.8, basket=6, returns=0.05,
                              discount_response=0.1, age=38),
    "deal_seekers":      dict(share=0.30, annual_spend=180, purchases=6, recency=140,
                              new_product_adoption=0.3, basket=2, returns=0.15,
                              discount_response=0.9, age=29),
    "lapsed_once":       dict(share=0.25, annual_spend=95, purchases=2, recency=280,
                              new_product_adoption=0.2, basket=1, returns=0.10,
                              discount_response=0.5, age=44),
    "trend_explorers":   dict(share=0.25, annual_spend=410, purchases=9, recency=60,
                              new_product_adoption=0.95, basket=4, returns=0.20,
                              discount_response=0.4, age=26),
}
FEATURES = ["annual_spend", "purchases_per_year", "days_since_last_order",
            "new_product_adoption", "avg_basket_size", "return_rate",
            "discount_response", "age"]


def generate_dataset():
    DATA_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    names = list(PERSONAS)
    persona = rng.choice(names, size=N_CUSTOMERS,
                         p=[PERSONAS[n]["share"] for n in names])
    rows = []
    for p in persona:
        c = PERSONAS[p]
        rows.append({
            "annual_spend": max(20, rng.normal(c["annual_spend"], c["annual_spend"] * 0.35)),
            "purchases_per_year": max(1, round(rng.normal(c["purchases"], c["purchases"] * 0.4))),
            "days_since_last_order": max(1, rng.normal(c["recency"], c["recency"] * 0.4)),
            "new_product_adoption": np.clip(rng.normal(c["new_product_adoption"], 0.15), 0, 1),
            "avg_basket_size": max(1, round(rng.normal(c["basket"], c["basket"] * 0.4))),
            "return_rate": np.clip(rng.normal(c["returns"], 0.05), 0, 0.5),
            "discount_response": np.clip(rng.normal(c["discount_response"], 0.15), 0, 1),
            "age": max(18, round(rng.normal(c["age"], 8))),
        })
    df = pd.DataFrame(rows)
    df.insert(0, "customer_id", np.arange(1, N_CUSTOMERS + 1))
    df["annual_spend"] = df["annual_spend"].round(2)
    df["days_since_last_order"] = df["days_since_last_order"].round(0).astype(int)
    df["new_product_adoption"] = df["new_product_adoption"].round(3)
    df["return_rate"] = df["return_rate"].round(3)
    df["discount_response"] = df["discount_response"].round(3)
    df.to_csv(DATA_DIR / "customers.csv", index=False)

    persona_of = dict(zip(df["customer_id"], persona))
    hubs = rng.choice(df["customer_id"].to_numpy(), size=15, replace=False)
    edges = set()
    attempts = 0
    while len(edges) < 1600 and attempts < 30000:
        attempts += 1
        a = rng.choice(df["customer_id"].to_numpy())
        prob = 0.75 if a in hubs else 0.15
        if rng.random() > prob:
            continue
        candidates = df[df["customer_id"] != a]["customer_id"].to_numpy()
        same_persona = [c for c in candidates if persona_of[c] == persona_of[a]]
        pool = same_persona if (same_persona and rng.random() < 0.7) else candidates
        b = int(rng.choice(pool))
        if (a, b) not in edges:
            edges.add((a, b))
    pd.DataFrame(sorted(edges), columns=["referrer_id", "referred_id"]).to_csv(
        DATA_DIR / "referrals.csv", index=False)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    ref = pd.read_csv(DATA_DIR / "referrals.csv")
    print(f"wrote customers.csv ({len(df)} customers, {len(FEATURES)} features) "
          f"and referrals.csv ({len(ref)} referral edges)")
    print(f"  unique referrers: {ref['referrer_id'].nunique()}, "
          f"max referrals per customer: {ref['referrer_id'].value_counts().max()}")
