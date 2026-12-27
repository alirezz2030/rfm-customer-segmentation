"""
Generate the synthetic retail dataset used as deterministic TEST DATA.

The headline analysis in this repository uses the real UCI Online Retail II
dataset (see ``src/download_data.py`` and ``data/raw/online_retail_ii.csv.gz``).
This script creates a reproducible synthetic file (default seed = 2025) with the
same column schema and deliberately injected data-quality issues so the test
suite can verify the cleaning, RFM and validation logic on known answers.

Run from the project root:
    python src/generate_data.py

Output:
    data/test_data/online_retail_ii_synthetic.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PRODUCTS = [
    "BLUE POLKA-DOT JUG",
    "CREAM CUPID HEARTS COAT HANGER",
    "GLASS STAR FROSTED T-LIGHT HOLDER",
    "JUMBO BAG RED RETROSPOT",
    "KNITTED UNION FLAG HOT WATER BOTTLE",
    "RED WOOLLY HOTTIE WHITE HOT WATER BOTTLE",
    "REGENCY CAKESTAND 3 TIER",
    "STRAWBERRY BONBONS BOX",
    "WHITE HANGING HEART T-LIGHT HOLDER",
    "WOODEN HEART ORNAMENT",
]
COUNTRIES = [
    "Belgium", "France", "Germany", "Italy",
    "Netherlands", "Spain", "Switzerland", "United Kingdom",
]

N_INVOICES = 5000
N_CUSTOMERS = 500
N_STOCKCODES = 99
N_OUTLIERS = 46
N_DUPLICATES = 100


def generate(seed: int = 2025) -> pd.DataFrame:
    """Return a 5,100-row synthetic transaction table with injected issues."""
    rng = np.random.default_rng(seed)

    # --- Base transactions: one line per invoice -------------------------
    n = N_INVOICES
    customers = [f"CUST-{i:04d}" for i in range(1, N_CUSTOMERS + 1)]
    stockcodes = [f"PROD-{i:03d}" for i in range(1, N_STOCKCODES + 1)]

    start = pd.Timestamp("2023-01-01")
    end = pd.Timestamp("2024-12-31")
    days = rng.integers(0, (end - start).days + 1, size=n)

    df = pd.DataFrame({
        "InvoiceNo": [f"INV-{100000 + i}" for i in range(n)],
        "StockCode": rng.choice(stockcodes, size=n),
        "Description": rng.choice(PRODUCTS, size=n),
        "Quantity": rng.integers(1, 20, size=n),          # 1..19 units
        "InvoiceDate": (start + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d"),
        "UnitPrice": np.round(rng.uniform(5, 200, size=n), 2),
        "CustomerID": rng.choice(customers, size=n),
        "Country": rng.choice(COUNTRIES, size=n),
    })

    # 1) Inconsistent case in ~1.6% of descriptions (do not title-case later)
    case_idx = rng.choice(n, size=int(round(n * 0.016)), replace=False)
    df.loc[case_idx, "Description"] = df.loc[case_idx, "Description"].str.lower()

    # 2) Missing CustomerID on ~8.5% of transactions
    miss_idx = rng.choice(n, size=int(round(n * 0.085)), replace=False)
    df.loc[miss_idx, "CustomerID"] = np.nan

    # 3) Returns / cancellations: ~5% of transactions get a negative quantity
    ret_idx = rng.choice(n, size=int(round(n * 0.05)), replace=False)
    df.loc[ret_idx, "Quantity"] = -rng.integers(1, 20, size=len(ret_idx))

    # 4) Zero / negative prices on ~3% of transactions (data-entry errors)
    badprice_idx = rng.choice(n, size=int(round(n * 0.03)), replace=False)
    df.loc[badprice_idx, "UnitPrice"] = np.where(
        rng.random(len(badprice_idx)) < 0.7, 0.0, -5.0
    )

    # 5) 46 extreme outlier rows: ONLY rows with a valid customer, positive
    #    quantity and positive price are eligible. Both Quantity and UnitPrice
    #    are set far above the normal ranges (1-19 units, $5-$200).
    eligible = df.index[
        df["CustomerID"].notna()
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
    ]
    out_idx = rng.choice(eligible, size=N_OUTLIERS, replace=False)
    df.loc[out_idx, "Quantity"] = rng.integers(120, 501, size=N_OUTLIERS)
    df.loc[out_idx, "UnitPrice"] = np.round(rng.uniform(520, 1990, size=N_OUTLIERS), 2)

    # 6) Append 100 exact duplicate rows (double-counted invoices)
    dup_rows = df.iloc[rng.choice(n, size=N_DUPLICATES, replace=False)].copy()
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Keep output columns in source order; row order of invoices is preserved.
    return df[["InvoiceNo", "StockCode", "Description", "Quantity",
               "InvoiceDate", "UnitPrice", "CustomerID", "Country"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/test_data/online_retail_ii_synthetic.csv"),
    )
    args = parser.parse_args()

    out = generate(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out):,} synthetic rows to {args.output} (seed={args.seed})")


if __name__ == "__main__":
    main()
