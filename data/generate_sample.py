"""Generate a small synthetic e-commerce CSV for instant demo.
Includes customer_id so cohort/retention analyses are possible.
Run: python data/generate_sample.py
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

CATEGORIES = ["Electronics", "Apparel", "Home", "Beauty", "Sports", "Books", "Toys"]
REGIONS = ["North", "South", "East", "West", "Central"]
PRODUCTS = {
    "Electronics": ["Headphones", "Smartwatch", "Speaker", "Tablet", "Charger"],
    "Apparel": ["T-Shirt", "Jeans", "Jacket", "Sneakers", "Hat"],
    "Home": ["Lamp", "Pillow", "Mug", "Blanket", "Candle"],
    "Beauty": ["Lipstick", "Perfume", "Cream", "Shampoo", "Mask"],
    "Sports": ["Yoga Mat", "Dumbbell", "Bottle", "Bag", "Resistance Band"],
    "Books": ["Novel", "Cookbook", "Memoir", "Manual", "Notebook"],
    "Toys": ["Puzzle", "Doll", "Lego Set", "Kite", "Board Game"],
}

START = datetime(2024, 1, 1)
DAYS = 365
N_CUSTOMERS = 220


def build_customers() -> list[dict]:
    customers = []
    for cid in range(1, N_CUSTOMERS + 1):
        first_day = random.randint(0, DAYS - 30)
        # Loyalty distribution: most one-and-done, some repeat heavy.
        loyalty = float(np.random.exponential(scale=1.6))
        n_orders = max(1, min(14, int(round(np.random.exponential(scale=max(0.6, loyalty))))))
        customers.append({
            "customer_id": f"CUST-{1000 + cid}",
            "age": random.randint(18, 72),
            "region": random.choice(REGIONS),
            "first_day": first_day,
            "n_orders": n_orders,
        })
    return customers


def make_row(idx: int, c: dict, order_day: int) -> dict:
    cat = random.choice(CATEGORIES)
    product = f"{random.choice(PRODUCTS[cat])} #{random.randint(1, 9)}"
    order_date = START + timedelta(days=order_day)
    delivery_days = max(1, int(np.random.normal(5, 2.5)))
    delivered_date = order_date + timedelta(days=delivery_days)
    base_price = round(float(np.random.lognormal(3.0, 0.6)), 2)
    qty = random.randint(1, 5)
    revenue = round(base_price * qty, 2)
    returned = random.random() < (0.18 if cat == "Apparel" else 0.06)
    rating = None if returned else random.choices([1, 2, 3, 4, 5], weights=[2, 3, 8, 25, 62])[0]
    return {
        "order_id": f"ORD-{10000 + idx}",
        "customer_id": c["customer_id"],
        "order_date": order_date.strftime("%Y-%m-%d"),
        "delivered_date": delivered_date.strftime("%Y-%m-%d"),
        "delivery_days": delivery_days,
        "category": cat,
        "product_name": product,
        "region": c["region"],
        "unit_price": base_price,
        "quantity": qty,
        "revenue": revenue,
        "returned": returned,
        "rating": rating,
        "customer_age": c["age"],
    }


def main():
    customers = build_customers()
    rows = []
    idx = 0
    for c in customers:
        cur_day = c["first_day"]
        for k in range(c["n_orders"]):
            if k > 0:
                # Gap between repeat orders — exponential ⇒ classic retention curve.
                cur_day = min(DAYS - 1, cur_day + max(1, int(np.random.exponential(scale=28))))
            rows.append(make_row(idx, c, cur_day))
            idx += 1

    df = pd.DataFrame(rows)
    df = df.sort_values("order_date").reset_index(drop=True)
    df["order_id"] = [f"ORD-{10000 + i}" for i in range(len(df))]

    out = Path(__file__).parent / "sample_ecommerce.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out} ({len(df)} rows, {df['customer_id'].nunique()} customers)")


if __name__ == "__main__":
    main()
