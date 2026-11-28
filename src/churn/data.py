"""Synthetic customer data for a telecom operator.

The generator is deterministic: the same seed always gives the same file, which makes
every result of the course reproducible. The ``drift`` argument simulates how the
customer base changes after a price increase (used on Day 4 to test monitoring).

    python -m churn.data --n 5000 --seed 42 --out data/raw/customers.csv
    python -m churn.data --n 1000 --seed 7 --drift 1.0 --out data/production/batch.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# The allowed values of the categorical columns. They are imported by the data contract
# (schema.py) and the API (api.py): one definition, no copy that could drift apart.
CONTRACTS = ["month-to-month", "one-year", "two-year"]
PAYMENT_METHODS = ["card", "bank-transfer", "electronic-check"]
INTERNET_SERVICES = ["fiber", "dsl", "none"]


def generate_customers(
    n: int, seed: int = 42, drift: float = 0.0, duplicates: bool = True
) -> pd.DataFrame:
    """Return ``n`` synthetic customers with a ``churn`` label (1 = the customer left).

    Like a real CRM export, the file is a little dirty: customers who joined this month
    (tenure 0) have no ``total_charges`` yet, and with ``duplicates`` about 0.5 % of the
    rows are exported twice (so the file has slightly more than ``n`` rows).

    ``drift`` = 0 reproduces the training distribution. ``drift`` = 1 simulates the
    market one year later: higher prices, more monthly contracts, more support calls,
    and a relationship between features and churn that has changed (concept drift):
    price matters more, long contracts protect less, and a new retention team now calls
    back every customer who contacts support, so support calls stop signalling churn.
    """
    # One seeded generator for every random draw: the same seed always gives the same
    # file. Never add a draw in the middle of this function: it would shift all the
    # following draws and silently change every dataset (and every metric of the course).
    rng = np.random.default_rng(seed)

    # Categorical columns. With drift, the mix moves towards month-to-month contracts.
    contract_p = np.array([0.50, 0.28, 0.22]) + drift * np.array([0.15, -0.07, -0.08])
    contract = rng.choice(CONTRACTS, size=n, p=contract_p / contract_p.sum())
    payment = rng.choice(PAYMENT_METHODS, size=n, p=[0.40, 0.30, 0.30])
    internet = rng.choice(INTERNET_SERVICES, size=n, p=[0.45, 0.35, 0.20])
    senior = rng.binomial(1, 0.16, size=n)

    # Tenure follows a skewed distribution: many recent customers, few very old ones.
    tenure = np.clip(rng.gamma(shape=1.6, scale=18.0, size=n), 0, 72).round().astype(int)
    # The bill depends on the internet offer, plus noise; drift adds the price increase.
    base_price = np.select([internet == "fiber", internet == "dsl"], [80.0, 55.0], 25.0)
    monthly = base_price + rng.normal(0, 12, size=n) + drift * 15.0
    monthly = np.clip(monthly, 18.0, 140.0).round(2)
    # Total charges are roughly tenure x monthly price (past prices varied by +/- 5 %).
    total = (monthly * tenure * rng.uniform(0.95, 1.05, size=n)).round(2)
    support_calls = rng.poisson(1.2 + drift * 0.8, size=n)

    # The "true" churn model: a logistic function of the features. Drift changes the
    # coefficients themselves (concept drift): contracts protect less, price matters
    # more, and support calls stop being a sign of churn (the retention team calls back).
    contract_effect = pd.Series(contract).map(
        {"month-to-month": 1.0, "one-year": -0.4, "two-year": -1.6}
    ).to_numpy() * (1.0 - 0.8 * drift)
    price_sensitivity = 0.03 + drift * 0.05
    logit = (
        -1.0
        - 0.045 * tenure
        + price_sensitivity * (monthly - 65.0)
        + (0.40 - 0.70 * drift) * support_calls
        + contract_effect
        + 0.55 * (payment == "electronic-check")
        + 0.35 * (internet == "fiber")
        + 0.30 * senior
    )
    # Draw the label: each customer churns with the probability given by the logit.
    churn = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))

    df = pd.DataFrame(
        {
            "customer_id": [f"C{seed:03d}-{i:06d}" for i in range(n)],
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": total,
            "contract": contract,
            "payment_method": payment,
            "internet_service": internet,
            "support_calls": support_calls,
            "is_senior": senior,
            "churn": churn,
        }
    )
    # Realistic defects of a CRM export, that the pipeline must handle:
    # 1. new customers (tenure 0) have not been billed yet, so their total is missing;
    df.loc[df["tenure_months"] == 0, "total_charges"] = np.nan
    # 2. about 0.5 % of the rows are exported twice (same customer id).
    if duplicates:
        df = pd.concat([df, df.sample(frac=0.005, random_state=seed)], ignore_index=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=5000, help="number of customers")
    parser.add_argument("--seed", type=int, default=42)  # same seed, same file, on every machine
    parser.add_argument("--drift", type=float, default=0.0, help="0 = training distribution")
    # Where the CRM export lands; DVC versions this file from Lab 1.4.
    parser.add_argument("--out", type=Path, default=Path("data/raw/customers.csv"))
    args = parser.parse_args()

    df = generate_customers(args.n, args.seed, args.drift)  # duplicates=True: the dirty export
    args.out.parent.mkdir(parents=True, exist_ok=True)  # create data/raw/ if needed
    df.to_csv(args.out, index=False)  # index=False: no extra unnamed column
    print(f"Wrote {len(df)} customers to {args.out} (churn rate {df['churn'].mean():.1%})")


if __name__ == "__main__":
    main()
