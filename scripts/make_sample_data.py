"""Reproduces the notebook's synthetic churn dataset (seed 42) into data/.

Run:  .venv\\Scripts\\python scripts/make_sample_data.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_churn(n: int = 800, seed: int = 42) -> pd.DataFrame:
    """Synthetic telecom churn data with deliberate defects (Eq. 2 of the paper).

    The target depends on contract type, tenure, monthly charges and
    satisfaction; 60 satisfaction scores are missing, 100 contract labels are
    upper-cased, total_charges is stored as text, and 4 rows are duplicated.
    """
    rng = np.random.default_rng(seed)
    ct = rng.choice(["month-to-month", "one year", "two year"], n, p=[.55, .25, .2])
    ten = rng.integers(0, 72, n)
    mon = rng.uniform(20, 110, n).round(2)
    sat = rng.integers(1, 6, n).astype(float)
    z = -2 + 1.6 * (ct == "month-to-month") - .03 * ten + .015 * mon - .25 * (sat - 3)
    df = pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(n)],
        "contract_type": ct,
        "tenure_months": ten,
        "monthly_charges": mon,
        "total_charges": [f"{t * m:,.2f}" if t else " " for t, m in zip(ten, mon)],
        "satisfaction_score": sat,
        "churn": np.where(rng.random(n) < 1 / (1 + np.exp(-z)), "yes", "no")})
    df.loc[rng.choice(n, 60, replace=False), "satisfaction_score"] = np.nan
    m = rng.choice(n, 100, replace=False)
    df.loc[m, "contract_type"] = df.loc[m, "contract_type"].str.upper()
    return pd.concat([df, df.sample(4, random_state=1)])


if __name__ == "__main__":
    out = os.path.join(ROOT, "data", "customer_churn.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    make_churn().to_csv(out, index=False)
    print("wrote", out)
