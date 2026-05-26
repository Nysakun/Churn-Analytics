"""
test_kpi.py
-----------
Unit tests for the KPI computation module.
Run: pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
import pytest
from kpi import compute_kpis, churn_by_segment, cohort_churn


@pytest.fixture
def sample_df():
    """Minimal synthetic dataframe for testing."""
    return pd.DataFrame({
        "customer_id":       ["C1", "C2", "C3", "C4", "C5"],
        "churned":           [1, 0, 1, 0, 0],
        "mrr":               [19.99, 39.99, 79.99, 199.99, 39.99],
        "mrr_lost":          [19.99, 0.0, 79.99, 0.0, 0.0],
        "plan_type":         ["Basic", "Standard", "Premium", "Enterprise", "Standard"],
        "contract_type":     ["Month-to-Month", "One Year", "Month-to-Month", "Two Year", "One Year"],
        "tenure_months":     [2, 14, 6, 36, 8],
        "support_tickets":   [6, 1, 4, 0, 2],
        "late_payments":     [3, 0, 1, 0, 0],
        "nps_score":         [2, 9, 4, 8, 7],
        "avg_monthly_usage": [15.0, 80.0, 45.0, 92.0, 65.0],
        "login_frequency":   [2, 18, 8, 25, 12],
        "features_used":     [1, 8, 4, 9, 6],
        "engagement_score":  [20.0, 75.0, 45.0, 88.0, 62.0],
        "is_high_risk":      [1, 0, 1, 0, 0],
        "signup_cohort":     ["2023-Q1", "2023-Q2", "2023-Q1", "2022-Q4", "2023-Q2"],
        "tenure_bucket":     ["0-3m", "13-24m", "4-6m", "24m+", "7-12m"],
    })


def test_compute_kpis_basic(sample_df):
    kpis = compute_kpis(sample_df)
    assert kpis["total_customers"] == 5
    assert kpis["churned_customers"] == 2
    assert kpis["active_customers"] == 3
    assert kpis["churn_rate_pct"] == 40.0


def test_compute_kpis_mrr(sample_df):
    kpis = compute_kpis(sample_df)
    assert kpis["mrr_lost"] == pytest.approx(19.99 + 79.99, rel=1e-3)
    assert kpis["active_mrr"] == pytest.approx(39.99 + 199.99 + 39.99, rel=1e-3)


def test_compute_kpis_high_risk(sample_df):
    kpis = compute_kpis(sample_df)
    assert kpis["high_risk_customers"] == 2
    assert kpis["high_risk_churn_rate"] == 100.0  # both high-risk customers churned


def test_churn_by_segment_returns_dataframe(sample_df):
    result = churn_by_segment(sample_df, "plan_type")
    assert isinstance(result, pd.DataFrame)
    assert "churn_rate" in result.columns
    assert "mrr_lost" in result.columns


def test_churn_by_segment_rates_between_0_and_1(sample_df):
    result = churn_by_segment(sample_df, "plan_type")
    assert result["churn_rate"].between(0, 1).all()


def test_cohort_churn_structure(sample_df):
    result = cohort_churn(sample_df)
    assert isinstance(result, pd.DataFrame)
    assert "churn_rate" in result.columns
    assert "mrr_retention" in result.columns
    # Cohorts should be sorted
    assert list(result["signup_cohort"]) == sorted(result["signup_cohort"].tolist())


def test_cohort_mrr_retention_between_0_and_1(sample_df):
    result = cohort_churn(sample_df)
    assert result["mrr_retention"].between(0, 1).all()


def test_kpi_nps_scores(sample_df):
    kpis = compute_kpis(sample_df)
    churned_nps = sample_df[sample_df["churned"] == 1]["nps_score"].mean()
    active_nps  = sample_df[sample_df["churned"] == 0]["nps_score"].mean()
    assert kpis["avg_nps_churned"] == pytest.approx(churned_nps, rel=1e-3)
    assert kpis["avg_nps_active"]  == pytest.approx(active_nps, rel=1e-3)
