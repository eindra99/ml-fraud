"""Generate a SYNTHETIC credit card transaction dataset.

This data is made up. The fraud patterns are ones we chose, so results
on it say nothing about real-world fraud. It exists so we can practise
on readable features, missing values, outliers and class imbalance.
"""
import numpy as np
import pandas as pd

from src.common.config import DATA_DIR, RANDOM_STATE

N_ROWS = 20_000
TARGET_FRAUD_RATE = 0.015  # tuning knob; gives roughly 2% fraud (real-world is often lower)
CATEGORIES = ["grocery", "restaurant", "fuel", "online", "electronics", "travel"]
CATEGORY_PROBS = [0.30, 0.20, 0.15, 0.20, 0.08, 0.07]
CATEGORY_RISK = {"grocery": -0.6, "restaurant": -0.4, "fuel": -0.2,
                 "online": 0.6, "electronics": 1.0, "travel": 0.7}


def generate(n_rows: int = N_ROWS, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "amount": rng.lognormal(mean=3.5, sigma=1.0, size=n_rows).round(2),
        "hour": rng.integers(0, 24, size=n_rows),
        "merchant_category": rng.choice(CATEGORIES, p=CATEGORY_PROBS, size=n_rows),
        "distance_from_home_km": rng.exponential(scale=15, size=n_rows).round(1),
        "is_foreign": (rng.random(n_rows) < 0.08).astype(int),
        "card_present": (rng.random(n_rows) < 0.65).astype(int),
        "txn_count_24h": rng.poisson(lam=3, size=n_rows),
        "customer_age": rng.integers(18, 81, size=n_rows).astype(float),
        "account_age_days": rng.integers(10, 4000, size=n_rows),
    })

    # Hidden "true" fraud logic (a model has to discover this)
    is_night = df["hour"].between(0, 5).astype(int)
    risk = (
        0.6 * np.log1p(df["amount"])
        + 0.9 * is_night
        + 0.03 * df["distance_from_home_km"]
        + 1.0 * df["is_foreign"]
        - 1.2 * df["card_present"]
        + 0.25 * df["txn_count_24h"]
        - 0.0004 * df["account_age_days"]
        + df["merchant_category"].map(CATEGORY_RISK)
        + rng.normal(0, 1.0, size=n_rows)          # noise: fraud is never perfectly predictable
    )
    # Choose the intercept so the fraud rate lands near the target
    intercept = -np.quantile(risk, 1 - TARGET_FRAUD_RATE)
    p_fraud = 1 / (1 + np.exp(-(risk + intercept) * 3))
    df["is_fraud"] = (rng.random(n_rows) < p_fraud).astype(int)

    # Messiness, on purpose
    df.loc[rng.random(n_rows) < 0.05, "distance_from_home_km"] = np.nan   # 5% missing
    df.loc[rng.random(n_rows) < 0.03, "customer_age"] = np.nan            # 3% missing
    outlier_idx = rng.choice(n_rows, size=20, replace=False)
    df.loc[outlier_idx, "amount"] *= 50                                   # a few huge amounts
    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate()
    path = DATA_DIR / "fraud_synthetic.csv"
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} rows to {path}")
    print(f"Fraud rate: {df['is_fraud'].mean():.2%}  ({df['is_fraud'].sum()} fraud cases)")


if __name__ == "__main__":
    main()