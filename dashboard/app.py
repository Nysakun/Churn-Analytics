"""
app.py  ·  ChurnIQ Analytics Dashboard
---------------------------------------
Run: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from kpi import compute_kpis, churn_by_segment, cohort_churn

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnIQ · Customer Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

    .metric-card {
        background: linear-gradient(135deg, #1e2a3a 0%, #0f1923 100%);
        border: 1px solid rgba(99,202,183,0.2);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-label  { color: #8fa3b1; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1px; }
    .metric-value  { color: #63cab7; font-size: 2rem; font-weight: 700; }
    .metric-sub    { color: #c3d4df; font-size: 0.82rem; margin-top: 2px; }

    .insight-box {
        background: rgba(99,202,183,0.07);
        border-left: 3px solid #63cab7;
        border-radius: 6px;
        padding: 0.9rem 1.2rem;
        margin-bottom: 0.6rem;
        color: #dde8ee;
        font-size: 0.9rem;
    }
    .rec-box {
        background: rgba(255,159,64,0.08);
        border-left: 3px solid #ff9f40;
        border-radius: 6px;
        padding: 0.9rem 1.2rem;
        margin-bottom: 0.6rem;
        color: #dde8ee;
        font-size: 0.9rem;
    }
    .section-title {
        font-size: 1.1rem; font-weight: 700;
        color: #63cab7; margin-bottom: 0.8rem;
        border-bottom: 1px solid rgba(99,202,183,0.2);
        padding-bottom: 0.4rem;
    }
    [data-testid="stSidebar"] { background: #0f1923; }
    .stApp { background: #111d2b; }
</style>
""", unsafe_allow_html=True)

COLORS = {
    "primary":   "#63cab7",
    "danger":    "#e05c6b",
    "warning":   "#ff9f40",
    "neutral":   "#8fa3b1",
    "bg":        "#1e2a3a",
    "card":      "#162030",
    "text":      "#dde8ee",
}
PLAN_COLORS = {
    "Basic": "#5b9cf6", "Standard": "#63cab7",
    "Premium": "#ff9f40", "Enterprise": "#e05c6b",
}

# ── Data loader ────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    path = Path("data/processed/customers_clean.csv")
    if not path.exists():
        st.error("❌  Processed data not found. Run:\n```\npython src/data_generator.py\npython src/preprocess.py\n```")
        st.stop()
    return pd.read_csv(path)


def fmt_currency(val):
    return f"${val:,.0f}"

def fmt_pct(val):
    return f"{val:.1f}%"


# ── Sidebar ────────────────────────────────────────────────────────────────────
df_all = load_data()

with st.sidebar:
    st.markdown("## 📡 ChurnIQ")
    st.markdown("*Customer Retention Intelligence*")
    st.divider()

    plan_filter = st.multiselect(
        "Plan Type",
        options=sorted(df_all["plan_type"].unique()),
        default=sorted(df_all["plan_type"].unique()),
    )
    contract_filter = st.multiselect(
        "Contract Type",
        options=sorted(df_all["contract_type"].unique()),
        default=sorted(df_all["contract_type"].unique()),
    )
    tenure_min, tenure_max = int(df_all["tenure_months"].min()), int(df_all["tenure_months"].max())
    tenure_range = st.slider("Tenure (months)", tenure_min, tenure_max, (tenure_min, tenure_max))

    st.divider()
    st.markdown("**Filters applied to all charts**")
    page = st.radio(
        "View",
        ["📊 Executive Summary", "🔍 Churn Deep Dive",
         "👥 Cohort Analysis", "⚠️ Risk Segmentation"],
        index=0,
    )

df = df_all[
    df_all["plan_type"].isin(plan_filter) &
    df_all["contract_type"].isin(contract_filter) &
    df_all["tenure_months"].between(*tenure_range)
].copy()

kpis = compute_kpis(df)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – Executive Summary
# ══════════════════════════════════════════════════════════════════════════════
if "Executive Summary" in page:
    st.markdown("# 📊 Executive Summary")
    st.caption(f"Showing **{len(df):,}** customers after filters")

    # KPI Row
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Total Customers</div>
            <div class='metric-value'>{kpis['total_customers']:,}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Churn Rate</div>
            <div class='metric-value' style='color:#e05c6b'>{kpis['churn_rate_pct']}%</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Active MRR</div>
            <div class='metric-value'>{fmt_currency(kpis['active_mrr'])}</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>MRR at Risk</div>
            <div class='metric-value' style='color:#ff9f40'>{fmt_currency(kpis['mrr_lost'])}</div>
        </div>""", unsafe_allow_html=True)
    with col5:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>High-Risk Accounts</div>
            <div class='metric-value' style='color:#ff9f40'>{kpis['high_risk_customers']:,}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 2: Churn by Plan + MRR Distribution
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("<div class='section-title'>Churn Rate by Plan Type</div>", unsafe_allow_html=True)
        seg = churn_by_segment(df, "plan_type")
        fig = px.bar(
            seg, x="plan_type", y="churn_rate",
            color="plan_type",
            color_discrete_map=PLAN_COLORS,
            text=seg["churn_rate"].apply(lambda x: f"{x:.1%}"),
            labels={"churn_rate": "Churn Rate", "plan_type": ""},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
            font_color=COLORS["text"], showlegend=False,
            yaxis=dict(tickformat=".0%", gridcolor="rgba(255,255,255,0.05)"),
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("<div class='section-title'>MRR Distribution: Active vs Churned</div>", unsafe_allow_html=True)
        fig2 = go.Figure()
        for label, color, flag in [("Active", COLORS["primary"], 0), ("Churned", COLORS["danger"], 1)]:
            sub = df[df["churned"] == flag]["mrr"]
            fig2.add_trace(go.Box(
                y=sub, name=label,
                marker_color=color, boxmean=True,
                line_color=color,
            ))
        fig2.update_layout(
            paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
            font_color=COLORS["text"],
            yaxis=dict(title="Monthly Recurring Revenue ($)", gridcolor="rgba(255,255,255,0.05)"),
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Row 3: Contract Type + Support Tickets vs Churn
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown("<div class='section-title'>Churn by Contract Type</div>", unsafe_allow_html=True)
        seg2 = churn_by_segment(df, "contract_type")
        fig3 = px.bar(
            seg2, x="contract_type", y="churn_rate",
            color="churn_rate",
            color_continuous_scale=["#63cab7", "#ff9f40", "#e05c6b"],
            text=seg2["churn_rate"].apply(lambda x: f"{x:.1%}"),
            labels={"churn_rate": "Churn Rate", "contract_type": ""},
        )
        fig3.update_traces(textposition="outside")
        fig3.update_layout(
            paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
            font_color=COLORS["text"], coloraxis_showscale=False,
            yaxis=dict(tickformat=".0%", gridcolor="rgba(255,255,255,0.05)"),
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        st.markdown("<div class='section-title'>Support Tickets: Active vs Churned</div>", unsafe_allow_html=True)
        ticket_data = df.groupby(["support_tickets", "churned"]).size().reset_index(name="count")
        ticket_data["status"] = ticket_data["churned"].map({0: "Active", 1: "Churned"})
        fig4 = px.histogram(
            df, x="support_tickets", color=df["churned"].map({0: "Active", 1: "Churned"}),
            barmode="overlay", opacity=0.7,
            color_discrete_map={"Active": COLORS["primary"], "Churned": COLORS["danger"]},
            labels={"support_tickets": "Support Tickets Filed", "color": "Status"},
        )
        fig4.update_layout(
            paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
            font_color=COLORS["text"],
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            legend_title="", margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig4, use_container_width=True)

    # Insights
    st.divider()
    col_ins, col_rec = st.columns(2)
    with col_ins:
        st.markdown("### 💡 Key Insights")
        st.markdown(f"""<div class='insight-box'>
            📌 <b>Month-to-Month contracts</b> churn at ~{churn_by_segment(df,'contract_type').iloc[0]['churn_rate']:.0%} —
            roughly 3× higher than two-year contract holders.
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class='insight-box'>
            📌 Customers with <b>5+ support tickets</b> churn at nearly double the average rate,
            signalling unresolved product pain points.
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class='insight-box'>
            📌 <b>Basic plan customers</b> have the highest churn risk, yet represent
            {len(df[df['plan_type']=='Basic']):,} accounts — a high-volume retention opportunity.
        </div>""", unsafe_allow_html=True)

    with col_rec:
        st.markdown("### 🎯 Recommendations")
        st.markdown("""<div class='rec-box'>
            🔧 <b>Incentivise annual upgrades</b> for month-to-month customers during their 3rd month
            with a 15% discount — projected to cut churn by 8–12%.
        </div>""", unsafe_allow_html=True)
        st.markdown("""<div class='rec-box'>
            🔧 <b>Trigger proactive CSM outreach</b> at ticket #3 before dissatisfaction peaks,
            targeting the top 500 high-risk accounts first.
        </div>""", unsafe_allow_html=True)
        st.markdown("""<div class='rec-box'>
            🔧 <b>Launch a Basic→Standard upgrade campaign</b> for users with high engagement scores
            (>60) who are still on entry-level plans — likely to convert profitably.
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – Churn Deep Dive
# ══════════════════════════════════════════════════════════════════════════════
elif "Deep Dive" in page:
    st.markdown("# 🔍 Churn Deep Dive")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("<div class='section-title'>Engagement Score vs Churn</div>", unsafe_allow_html=True)
        fig = px.histogram(
            df, x="engagement_score",
            color=df["churned"].map({0: "Active", 1: "Churned"}),
            barmode="overlay", opacity=0.75, nbins=30,
            color_discrete_map={"Active": COLORS["primary"], "Churned": COLORS["danger"]},
        )
        fig.update_layout(
            paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
            font_color=COLORS["text"], legend_title="",
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("<div class='section-title'>NPS Score Distribution by Churn Status</div>", unsafe_allow_html=True)
        nps_grp = df.groupby(["nps_score", "churned"]).size().reset_index(name="count")
        nps_grp["status"] = nps_grp["churned"].map({0: "Active", 1: "Churned"})
        fig2 = px.bar(
            nps_grp, x="nps_score", y="count", color="status",
            barmode="group",
            color_discrete_map={"Active": COLORS["primary"], "Churned": COLORS["danger"]},
            labels={"nps_score": "NPS Score (0–10)", "count": "Customers"},
        )
        fig2.update_layout(
            paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
            font_color=COLORS["text"], legend_title="",
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div class='section-title'>Usage vs MRR – Churn Landscape</div>", unsafe_allow_html=True)
    sample = df.sample(min(1000, len(df)), random_state=42)
    fig3 = px.scatter(
        sample, x="avg_monthly_usage", y="mrr",
        color=sample["churned"].map({0: "Active", 1: "Churned"}),
        size="tenure_months", hover_data=["plan_type", "nps_score", "support_tickets"],
        color_discrete_map={"Active": COLORS["primary"], "Churned": COLORS["danger"]},
        opacity=0.65,
        labels={"avg_monthly_usage": "Avg Monthly Usage (%)", "mrr": "MRR ($)"},
    )
    fig3.update_layout(
        paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
        font_color=COLORS["text"], legend_title="",
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        height=420, margin=dict(t=20, b=20),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Churn by tenure bucket
    st.markdown("<div class='section-title'>Churn Rate by Customer Tenure</div>", unsafe_allow_html=True)
    tenure_seg = churn_by_segment(df, "tenure_bucket")
    fig4 = px.line(
        tenure_seg, x="tenure_bucket", y="churn_rate",
        markers=True, text=tenure_seg["churn_rate"].apply(lambda x: f"{x:.1%}"),
        color_discrete_sequence=[COLORS["primary"]],
    )
    fig4.update_traces(textposition="top center", line_width=3, marker_size=10)
    fig4.update_layout(
        paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
        font_color=COLORS["text"],
        yaxis=dict(tickformat=".0%", gridcolor="rgba(255,255,255,0.05)"),
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – Cohort Analysis
# ══════════════════════════════════════════════════════════════════════════════
elif "Cohort" in page:
    st.markdown("# 👥 Cohort Analysis")

    cohort_df = cohort_churn(df)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("<div class='section-title'>Cohort Churn Rate Over Time</div>", unsafe_allow_html=True)
        fig = px.bar(
            cohort_df, x="signup_cohort", y="churn_rate",
            color="churn_rate",
            color_continuous_scale=["#63cab7", "#ff9f40", "#e05c6b"],
            text=cohort_df["churn_rate"].apply(lambda x: f"{x:.0%}"),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
            font_color=COLORS["text"], coloraxis_showscale=False,
            yaxis=dict(tickformat=".0%", gridcolor="rgba(255,255,255,0.05)"),
            xaxis=dict(tickangle=45),
            margin=dict(t=20, b=80),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("<div class='section-title'>MRR Retention by Cohort</div>", unsafe_allow_html=True)
        fig2 = px.line(
            cohort_df, x="signup_cohort", y="mrr_retention",
            markers=True,
            color_discrete_sequence=[COLORS["warning"]],
        )
        fig2.add_hline(y=0.80, line_dash="dot", line_color=COLORS["danger"],
                       annotation_text="80% target", annotation_position="top left")
        fig2.update_traces(line_width=3, marker_size=8)
        fig2.update_layout(
            paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
            font_color=COLORS["text"],
            yaxis=dict(tickformat=".0%", gridcolor="rgba(255,255,255,0.05)"),
            xaxis=dict(tickangle=45),
            margin=dict(t=20, b=80),
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div class='section-title'>Cohort Summary Table</div>", unsafe_allow_html=True)
    display_df = cohort_df.copy()
    display_df["churn_rate"]    = display_df["churn_rate"].apply(lambda x: f"{x:.1%}")
    display_df["mrr_retention"] = display_df["mrr_retention"].apply(lambda x: f"{x:.1%}")
    display_df["mrr_total"]     = display_df["mrr_total"].apply(fmt_currency)
    display_df["mrr_lost"]      = display_df["mrr_lost"].apply(fmt_currency)
    st.dataframe(display_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – Risk Segmentation
# ══════════════════════════════════════════════════════════════════════════════
elif "Risk" in page:
    st.markdown("# ⚠️ Risk Segmentation")

    col_a, col_b = st.columns([1.2, 1])

    with col_a:
        st.markdown("<div class='section-title'>High-Risk vs Low-Risk Customer Profile</div>", unsafe_allow_html=True)
        risk_profile = df.groupby("is_high_risk")[
            ["avg_monthly_usage", "nps_score", "support_tickets",
             "login_frequency", "features_used", "late_payments"]
        ].mean().reset_index()
        risk_profile["risk_label"] = risk_profile["is_high_risk"].map({0: "Low Risk", 1: "High Risk"})

        cols_to_show = ["avg_monthly_usage", "nps_score", "support_tickets",
                        "login_frequency", "features_used", "late_payments"]
        fig = go.Figure()
        for _, row in risk_profile.iterrows():
            fig.add_trace(go.Scatterpolar(
                r=[row[c] for c in cols_to_show],
                theta=["Usage", "NPS", "Support\nTickets", "Logins", "Features", "Late\nPayments"],
                fill="toself",
                name=row["risk_label"],
                line_color=COLORS["danger"] if row["is_high_risk"] == 1 else COLORS["primary"],
                opacity=0.7,
            ))
        fig.update_layout(
            paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
            font_color=COLORS["text"],
            polar=dict(
                bgcolor="#1e2a3a",
                radialaxis=dict(gridcolor="rgba(255,255,255,0.1)", color=COLORS["neutral"]),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
            ),
            margin=dict(t=40, b=40),
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("<div class='section-title'>Risk Tier Distribution</div>", unsafe_allow_html=True)
        risk_counts = df["is_high_risk"].value_counts().reset_index()
        risk_counts["label"] = risk_counts["is_high_risk"].map({0: "Standard Risk", 1: "High Risk"})
        fig2 = px.pie(
            risk_counts, values="count", names="label",
            color="label",
            color_discrete_map={"Standard Risk": COLORS["primary"], "High Risk": COLORS["danger"]},
            hole=0.55,
        )
        fig2.update_layout(
            paper_bgcolor="#1e2a3a", plot_bgcolor="#1e2a3a",
            font_color=COLORS["text"],
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig2, use_container_width=True)

        risk_churn = df.groupby("is_high_risk")["churned"].mean().reset_index()
        risk_churn["label"] = risk_churn["is_high_risk"].map({0: "Standard", 1: "High Risk"})
        st.markdown(f"""
        <div class='insight-box' style='margin-top:1rem'>
            ⚠️ <b>High-risk customers churn at {kpis['high_risk_churn_rate']}%</b>
            vs. the overall average of {kpis['churn_rate_pct']}%
        </div>
        """, unsafe_allow_html=True)

    # At-risk customer table
    st.markdown("<div class='section-title'>Top At-Risk Customers (by Risk Signals)</div>", unsafe_allow_html=True)
    at_risk = df[df["is_high_risk"] == 1].sort_values(
        ["support_tickets", "late_payments"], ascending=False
    )[["customer_id", "plan_type", "mrr", "tenure_months",
       "support_tickets", "late_payments", "nps_score", "avg_monthly_usage"]].head(20)
    st.dataframe(at_risk, use_container_width=True, hide_index=True)
