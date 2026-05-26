"""
data_generator.py
-----------------
Generates a realistic synthetic telecom customer churn dataset.
Fixed random seed ensures full reproducibility.
Run: python src/data_generator.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
N_CUSTOMERS = 5000
OUTPUT_PATH = Path("data/raw/customers.csv")


def generate_customers(n: int = N_CUSTOMERS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- Demographics & Account ---
    customer_ids = [f"CUST-{str(i).zfill(5)}" for i in range(1, n + 1)]
    signup_months = rng.integers(1, 49, size=n)          # months ago (1–48)
    tenure_months = signup_months.copy()

    plan_types = rng.choice(
        ["Basic", "Standard", "Premium", "Enterprise"],
        size=n,
        p=[0.30, 0.35, 0.25, 0.10],
    )
    plan_mrr = {
        "Basic": 19.99,
        "Standard": 39.99,
        "Premium": 79.99,
        "Enterprise": 199.99,
    }
    mrr = np.array([plan_mrr[p] for p in plan_types])

    payment_methods = rng.choice(
        ["Credit Card", "Bank Transfer", "PayPal", "Check"],
        size=n,
        p=[0.50, 0.25, 0.20, 0.05],
    )
    contract_types = rng.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        size=n,
        p=[0.55, 0.25, 0.20],
    )

    # --- Usage & Engagement ---
    avg_monthly_usage = np.clip(rng.normal(loc=65, scale=25, size=n), 0, 100)
    login_frequency   = np.clip(rng.normal(loc=12, scale=6, size=n), 0, 30).astype(int)
    features_used     = rng.integers(1, 10, size=n)
    support_tickets   = rng.integers(0, 10, size=n)
    nps_score         = rng.integers(0, 11, size=n)          # 0–10

    # --- Financial Signals ---
    discount_pct      = rng.choice([0, 10, 15, 20, 25], size=n, p=[0.50, 0.20, 0.15, 0.10, 0.05])
    late_payments     = rng.integers(0, 6, size=n)
    payment_failures  = (rng.random(size=n) < 0.08).astype(int)

    # --- Churn Probability (business-logic driven) ---
    churn_prob = np.zeros(n)

    # High-risk signals
    churn_prob += np.where(contract_types == "Month-to-Month", 0.20, 0.0)
    churn_prob += np.where(support_tickets >= 5, 0.15, 0.0)
    churn_prob += np.where(avg_monthly_usage < 25, 0.18, 0.0)
    churn_prob += np.where(late_payments >= 3, 0.12, 0.0)
    churn_prob += np.where(payment_failures == 1, 0.20, 0.0)
    churn_prob += np.where(nps_score <= 3, 0.15, 0.0)
    churn_prob += np.where(login_frequency <= 3, 0.10, 0.0)
    churn_prob += np.where(tenure_months <= 3, 0.10, 0.0)

    # Protective signals
    churn_prob -= np.where(contract_types == "Two Year", 0.15, 0.0)
    churn_prob -= np.where(tenure_months >= 24, 0.10, 0.0)
    churn_prob -= np.where(nps_score >= 8, 0.10, 0.0)
    churn_prob -= np.where(features_used >= 7, 0.08, 0.0)
    churn_prob -= np.where(plan_types == "Enterprise", 0.10, 0.0)

    # Slight noise + clip
    churn_prob += rng.normal(0, 0.05, size=n)
    churn_prob = np.clip(churn_prob, 0.02, 0.90)

    churned = (rng.random(size=n) < churn_prob).astype(int)

    # --- Months to churn (only meaningful if churned) ---
    months_to_churn = np.where(
        churned == 1,
        np.clip(rng.integers(1, tenure_months + 1, size=n), 1, tenure_months),
        np.nan,
    )

    # --- Cohort (signup quarter) ---
    cohort_map = {
        range(1, 4): "2022-Q1", range(4, 7): "2022-Q2",
        range(7, 10): "2022-Q3", range(10, 13): "2022-Q4",
        range(13, 16): "2023-Q1", range(16, 19): "2023-Q2",
        range(19, 22): "2023-Q3", range(22, 25): "2023-Q4",
        range(25, 28): "2024-Q1", range(28, 31): "2024-Q2",
        range(31, 34): "2024-Q3", range(34, 37): "2024-Q4",
        range(37, 40): "2025-Q1", range(40, 43): "2025-Q2",
        range(43, 49): "2025-Q3",
    }

    def get_cohort(months_ago):
        for r, label in cohort_map.items():
            if months_ago in r:
                return label
        return "2025-Q3"

    cohorts = [get_cohort(m) for m in signup_months]

    df = pd.DataFrame({
        "customer_id":       customer_ids,
        "tenure_months":     tenure_months,
        "signup_cohort":     cohorts,
        "plan_type":         plan_types,
        "contract_type":     contract_types,
        "payment_method":    payment_methods,
        "mrr":               mrr.round(2),
        "discount_pct":      discount_pct,
        "avg_monthly_usage": avg_monthly_usage.round(1),
        "login_frequency":   login_frequency,
        "features_used":     features_used,
        "support_tickets":   support_tickets,
        "late_payments":     late_payments,
        "payment_failure":   payment_failures,
        "nps_score":         nps_score,
        "churned":           churned,
        "months_to_churn":   months_to_churn,
    })

    return df


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_customers()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"✅  Dataset saved → {OUTPUT_PATH}")
    print(f"   Rows: {len(df):,}  |  Churn rate: {df['churned'].mean():.1%}")
    print(df.head(3).to_string())
