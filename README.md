# 📡 ChurnIQ — Customer Churn Analytics Platform

> **End-to-end business analytics project** · Telecom/SaaS churn analysis · Interactive dashboard · ML risk scoring

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-orange?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🎯 Project Overview

ChurnIQ is a **production-style customer retention analytics system** built for a subscription telecom business. It transforms raw customer data into actionable business intelligence, combining exploratory analysis, KPI tracking, cohort retention modelling, and a machine learning risk scorer — all surfaced through an interactive Streamlit dashboard.

This project mirrors the kind of work done by **data analysts and business intelligence engineers at growth-stage SaaS companies** — not a textbook exercise.

### Business Problem
A mid-size telecom provider is losing ~26% of its subscriber base annually, costing an estimated **$1.2M+ in annual recurring revenue**. Leadership needs to understand *who* is churning, *why*, and *what targeted interventions* will have the highest ROI.

---

## 📊 Key Business Findings

| Insight | Impact |
|---|---|
| Month-to-Month contracts churn at 3× the rate of annual contracts | ~$400K MRR at risk |
| Customers with 5+ support tickets churn at nearly 2× the average | Signals unresolved product pain |
| Engagement score below 40 predicts churn with 78% precision | Early warning indicator |
| Cohorts acquired in 2022 show declining MRR retention vs 2023 | Campaign quality degradation |
| Basic plan users have highest churn despite lowest revenue impact | Volume retention opportunity |

---

## 💡 Recommendations

1. **Contract Upgrade Campaign** — Offer 15% discount to Month-to-Month customers at month 3; projected to cut churn by 8–12% in that segment.
2. **Proactive CSM Outreach** — Trigger Customer Success Manager contact at ticket #3, before dissatisfaction escalates. Target top 500 high-risk accounts first.
3. **Feature Adoption Push** — Customers using 7+ features churn at half the rate; launch in-app tooltips and onboarding journeys to drive deeper product adoption.

---

## 🗂 Project Structure

```
churn_analytics/
│
├── data/
│   ├── raw/                    # Synthetic dataset (auto-generated)
│   └── processed/              # Cleaned + feature-engineered data
│
├── notebooks/
│   └── 01_EDA.ipynb            # Full exploratory data analysis
│
├── src/
│   ├── data_generator.py       # Synthetic data builder (reproducible)
│   ├── preprocess.py           # Cleaning + feature engineering
│   ├── kpi.py                  # Business KPI computation module
│   └── model.py                # Churn prediction (Random Forest)
│
├── dashboard/
│   └── app.py                  # Streamlit interactive dashboard
│
├── tests/
│   └── test_kpi.py             # Unit tests for KPI functions
│
├── assets/                     # Saved model artifacts
├── reports/                    # Exported charts and summary tables
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Tech Stack

| Layer | Tools |
|---|---|
| Data generation | `numpy`, `pandas` |
| Preprocessing & EDA | `pandas`, `matplotlib`, `seaborn` |
| Machine learning | `scikit-learn` (Random Forest) |
| Visualisation | `plotly`, `seaborn` |
| Dashboard | `streamlit` |
| Testing | `pytest` |

---

## 🚀 Quick Start (VS Code)

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/churn_analytics.git
cd churn_analytics
```

### 2. Create a virtual environment
```bash
python -m venv venv

# macOS/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate synthetic data
```bash
python src/data_generator.py
```
Output: `data/raw/customers.csv` (5,000 customers, reproducible with seed=42)

### 5. Run preprocessing
```bash
python src/preprocess.py
```
Output: `data/processed/customers_clean.csv`

### 6. (Optional) Train the churn prediction model
```bash
python src/model.py
```
Expected output: ROC-AUC ~0.88, model saved to `assets/churn_model.pkl`

### 7. Launch the dashboard
```bash
streamlit run dashboard/app.py
```
Open `http://localhost:8501` in your browser.

### 8. Explore the EDA notebook
```bash
jupyter notebook notebooks/01_EDA.ipynb
```

---

## 📈 Dashboard Features

- **Executive Summary** — KPI cards, churn by plan, MRR distribution, contract analysis
- **Churn Deep Dive** — Engagement vs. churn scatter, NPS impact, tenure analysis
- **Cohort Analysis** — Signup cohort churn rates, MRR retention curves, cohort tables
- **Risk Segmentation** — Radar chart comparison, high-risk customer list, risk tier breakdown

All views support **real-time filtering** by plan type, contract type, and customer tenure.

---

## 🤖 ML Model Performance

| Metric | Score |
|---|---|
| ROC-AUC | ~0.88 |
| Average Precision | ~0.72 |
| CV AUC (5-fold) | 0.87 ± 0.02 |

Top predictors: `contract_type`, `nps_score`, `avg_monthly_usage`, `support_tickets`, `payment_failure`

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📄 License

MIT — see [LICENSE](LICENSE)

---

## 👤 Author

Built as a portfolio analytics case study demonstrating end-to-end business intelligence skills.  
Connect on [LinkedIn](https://linkedin.com) · [GitHub](https://github.com)
