"""
preprocess.py
-------------
Loads raw customer data, cleans it, engineers features,
and saves a processed dataset ready for analysis and modelling.
Run: python src/preprocess.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

RAW_PATH       = Path("data/raw/customers.csv")
PROCESSED_PATH = Path("data/processed/customers_clean.csv")


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows from {path}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Ensure correct dtypes ---
    cat_cols = ["plan_type", "contract_type", "payment_method", "signup_cohort"]
    for c in cat_cols:
        df[c] = df[c].astype("category")

    df["churned"]         = df["churned"].astype(int)
    df["payment_failure"] = df["payment_failure"].astype(int)

    # --- Cap extreme outliers (IQR method) ---
    numeric_cols = ["avg_monthly_usage", "support_tickets", "late_payments"]
    for col in numeric_cols:
        q1, q3 = df[col].quantile([0.01, 0.99])
        df[col] = df[col].clip(lower=q1, upper=q3)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Revenue-at-risk
    df["arr"]         = (df["mrr"] * 12).round(2)
    df["discounted_mrr"] = (df["mrr"] * (1 - df["discount_pct"] / 100)).round(2)

    # Engagement score (0–100 normalised composite)
    df["engagement_score"] = (
        0.35 * (df["avg_monthly_usage"] / 100) +
        0.25 * (df["login_frequency"] / 30) +
        0.20 * (df["features_used"] / 10) +
        0.20 * (df["nps_score"] / 10)
    ).round(4) * 100

    # Risk flags
    df["is_high_risk"] = (
        (df["support_tickets"] >= 5) |
        (df["avg_monthly_usage"] < 25) |
        (df["late_payments"] >= 3) |
        (df["payment_failure"] == 1) |
        (df["nps_score"] <= 3)
    ).astype(int)

    # Tenure bucket
    bins   = [0, 3, 6, 12, 24, 100]
    labels = ["0-3m", "4-6m", "7-12m", "13-24m", "24m+"]
    df["tenure_bucket"] = pd.cut(df["tenure_months"], bins=bins, labels=labels)

    # NPS segment
    df["nps_segment"] = pd.cut(
        df["nps_score"],
        bins=[-1, 6, 8, 10],
        labels=["Detractor", "Passive", "Promoter"],
    )

    # MRR lost (if churned)
    df["mrr_lost"] = np.where(df["churned"] == 1, df["mrr"], 0.0)

    return df


def save(df: pd.DataFrame, path: Path = PROCESSED_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✅  Processed data saved → {path}")
    print(f"   Shape: {df.shape}  |  Churn rate: {df['churned'].mean():.1%}")


if __name__ == "__main__":
    df = load_raw()
    df = clean(df)
    df = engineer_features(df)
    save(df)
