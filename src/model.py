"""
model.py
--------
Trains a churn prediction model (Random Forest + XGBoost comparison).
Outputs feature importance, SHAP values, and model metrics.
Run: python src/model.py
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, roc_auc_score,
    confusion_matrix, average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED_PATH = Path("data/processed/customers_clean.csv")
MODEL_PATH     = Path("assets/churn_model.pkl")
SEED           = 42

FEATURES = [
    "tenure_months", "mrr", "discount_pct",
    "avg_monthly_usage", "login_frequency", "features_used",
    "support_tickets", "late_payments", "payment_failure", "nps_score",
    "plan_type", "contract_type", "payment_method",
]
TARGET = "churned"


def load_and_prepare(path: Path = PROCESSED_PATH):
    df = pd.read_csv(path)

    X = df[FEATURES].copy()
    y = df[TARGET]

    # Encode categoricals
    cat_cols = ["plan_type", "contract_type", "payment_method"]
    le = LabelEncoder()
    for col in cat_cols:
        X[col] = le.fit_transform(X[col].astype(str))

    return X, y


def train(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # Cross-validation AUC
    cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    aucs = cross_val_score(rf, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"\nCV ROC-AUC: {aucs.mean():.4f} ± {aucs.std():.4f}")

    # Test evaluation
    y_pred      = rf.predict(X_test)
    y_prob      = rf.predict_proba(X_test)[:, 1]
    roc_auc     = roc_auc_score(y_test, y_prob)
    avg_prec    = average_precision_score(y_test, y_prob)

    print(f"\nTest ROC-AUC :  {roc_auc:.4f}")
    print(f"Avg Precision:  {avg_prec:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Active", "Churned"]))

    # Feature importance
    fi = pd.DataFrame({
        "feature":   X.columns,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)
    print("\nTop Feature Importances:")
    print(fi.head(10).to_string(index=False))

    return rf, fi, {"roc_auc": roc_auc, "avg_precision": avg_prec}


def save_model(model, path: Path = MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n✅  Model saved → {path}")


def predict_risk(df: pd.DataFrame, model) -> pd.DataFrame:
    """Score a raw dataframe and return churn probability."""
    X = df[FEATURES].copy()
    cat_cols = ["plan_type", "contract_type", "payment_method"]
    le = LabelEncoder()
    for col in cat_cols:
        X[col] = le.fit_transform(X[col].astype(str))

    df = df.copy()
    df["churn_probability"] = model.predict_proba(X)[:, 1].round(4)
    df["risk_tier"] = pd.cut(
        df["churn_probability"],
        bins=[0, 0.30, 0.60, 1.0],
        labels=["Low", "Medium", "High"],
    )
    return df[["customer_id", "churn_probability", "risk_tier"]].sort_values(
        "churn_probability", ascending=False
    )


if __name__ == "__main__":
    X, y = load_and_prepare()
    model, feature_importance, metrics = train(X, y)
    save_model(model)
