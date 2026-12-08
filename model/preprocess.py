"""Preprocessing logic for the Telco customer churn project.

Everything that turns a *raw* customer record into model-ready features lives
here, so the notebook (training) and the Streamlit app (inference) run exactly
the same code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "Churn"
ID_COL = "customerID"

# ---------------------------------------------------------------- raw schema
CATEGORICAL_RAW = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERIC_RAW = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
RAW_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

# ----------------------------------------------------- engineered feature sets
ENGINEERED_NUMERIC = ["n_addons", "avg_monthly_spend", "charge_gap", "autopay"]
ENGINEERED_CATEGORICAL = ["tenure_group"]
NUMERIC_FEATURES = NUMERIC_RAW + ENGINEERED_NUMERIC
CATEGORICAL_FEATURES = CATEGORICAL_RAW + ENGINEERED_CATEGORICAL

# Columns that are explained together in the app (tenure and total charges
# carry almost the same information, so they are switched off as one block).
EXPLAIN_GROUPS = {
    "Tenure & total charges": ["tenure", "TotalCharges"],
    "Monthly charges": ["MonthlyCharges"],
    "Contract type": ["Contract"],
    "Internet service": ["InternetService"],
    "Payment method": ["PaymentMethod"],
    "Paperless billing": ["PaperlessBilling"],
    "Tech support": ["TechSupport"],
    "Online security": ["OnlineSecurity"],
    "Online backup": ["OnlineBackup"],
    "Device protection": ["DeviceProtection"],
    "Streaming TV": ["StreamingTV"],
    "Streaming movies": ["StreamingMovies"],
    "Phone service": ["PhoneService"],
    "Multiple lines": ["MultipleLines"],
    "Senior citizen": ["SeniorCitizen"],
    "Partner": ["Partner"],
    "Dependents": ["Dependents"],
    "Gender": ["gender"],
}


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the known data-quality problems of the raw Telco file."""
    df = df.copy()
    # TotalCharges arrives as text and has blanks for brand-new customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df.loc[df["tenure"].eq(0) & df["TotalCharges"].isna(), "TotalCharges"] = 0.0
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce")
    for col in CATEGORICAL_RAW:
        df[col] = df[col].astype("string").str.strip().astype(object)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the engineered columns used by the model."""
    df = df.copy()
    df["n_addons"] = (df[ADDON_COLS] == "Yes").sum(axis=1)

    tenure = df["tenure"].astype(float)
    safe_tenure = tenure.where(tenure > 0, 1.0)
    df["avg_monthly_spend"] = np.where(
        tenure > 0, df["TotalCharges"] / safe_tenure, df["MonthlyCharges"]
    )
    # > 0 means the customer now pays more than they did on average so far.
    df["charge_gap"] = df["MonthlyCharges"] - df["avg_monthly_spend"]

    df["autopay"] = (
        df["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)
    )
    df["tenure_group"] = pd.cut(
        tenure,
        bins=[-1, 12, 24, 48, 100],
        labels=["0-12 m", "13-24 m", "25-48 m", "49+ m"],
    ).astype(object)
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw frame (with or without ID/target columns) -> cleaned + engineered frame."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")
    df = clean_raw(df[RAW_FEATURES])
    return add_features(df)


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def build_pipeline(classifier, use_smote: bool = False) -> Pipeline:
    """Full model: raw frame in, churn score out.

    The ``smote`` step is always present so it can be switched on/off during
    hyper-parameter search ("passthrough" = disabled). SMOTE is only applied
    while fitting, never when predicting.
    """
    return Pipeline([
        ("prepare", FunctionTransformer(prepare_features)),
        ("preprocess", build_preprocessor()),
        ("smote", SMOTE(random_state=42) if use_smote else "passthrough"),
        ("model", classifier),
    ])
