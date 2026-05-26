"""
kpi.py
------
Computes core business KPIs from the processed dataset.
Returns a dict of metrics used by the dashboard and reports.
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED_PATH = Path("data/processed/customers_clean.csv")


def load(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def compute_kpis(df: pd.DataFrame) -> dict:
    total       = len(df)
    churned_df  = df[df["churned"] == 1]
    active_df   = df[df["churned"] == 0]

    kpis = {
        # Volume
        "total_customers":    total,
        "churned_customers":  len(churned_df),
        "active_customers":   len(active_df),
        "churn_rate_pct":     round(len(churned_df) / total * 100, 2),

        # Revenue
        "total_mrr":          round(df["mrr"].sum(), 2),
        "active_mrr":         round(active_df["mrr"].sum(), 2),
        "mrr_lost":           round(churned_df["mrr"].sum(), 2),
        "avg_mrr_active":     round(active_df["mrr"].mean(), 2),
        "avg_mrr_churned":    round(churned_df["mrr"].mean(), 2),

        # Engagement
        "avg_engagement_active":  round(active_df["engagement_score"].mean(), 1),
        "avg_engagement_churned": round(churned_df["engagement_score"].mean(), 1),
        "avg_tenure_active":      round(active_df["tenure_months"].mean(), 1),
        "avg_tenure_churned":     round(churned_df["tenure_months"].mean(), 1),

        # Risk
        "high_risk_customers": int(df["is_high_risk"].sum()),
        "high_risk_churn_rate": round(
            df[df["is_high_risk"] == 1]["churned"].mean() * 100, 2
        ),

        # Support
        "avg_tickets_churned": round(churned_df["support_tickets"].mean(), 2),
        "avg_tickets_active":  round(active_df["support_tickets"].mean(), 2),

        # NPS
        "avg_nps_active":     round(active_df["nps_score"].mean(), 2),
        "avg_nps_churned":    round(churned_df["nps_score"].mean(), 2),
    }
    return kpis


def churn_by_segment(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Return churn rate, count, and MRR lost per segment."""
    grp = df.groupby(col, observed=True).agg(
        total=("churned", "count"),
        churned=("churned", "sum"),
        mrr_lost=("mrr_lost", "sum"),
        avg_mrr=("mrr", "mean"),
        avg_tenure=("tenure_months", "mean"),
    ).reset_index()
    grp["churn_rate"] = (grp["churned"] / grp["total"]).round(4)
    grp["mrr_lost"]   = grp["mrr_lost"].round(2)
    grp["avg_mrr"]    = grp["avg_mrr"].round(2)
    grp["avg_tenure"] = grp["avg_tenure"].round(1)
    return grp.sort_values("churn_rate", ascending=False)


def cohort_churn(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly cohort-level churn rates."""
    cohort = df.groupby("signup_cohort", observed=True).agg(
        total=("churned", "count"),
        churned=("churned", "sum"),
        mrr_total=("mrr", "sum"),
        mrr_lost=("mrr_lost", "sum"),
    ).reset_index()
    cohort["churn_rate"] = (cohort["churned"] / cohort["total"]).round(4)
    cohort["mrr_retention"] = (1 - cohort["mrr_lost"] / cohort["mrr_total"]).round(4)
    return cohort.sort_values("signup_cohort")


if __name__ == "__main__":
    df   = load()
    kpis = compute_kpis(df)
    print("\n=== KPI Summary ===")
    for k, v in kpis.items():
        print(f"  {k:<35} {v}")

    print("\n=== Churn by Plan Type ===")
    print(churn_by_segment(df, "plan_type").to_string(index=False))

    print("\n=== Cohort Churn ===")
    print(cohort_churn(df).to_string(index=False))
