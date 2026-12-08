"""Inference helpers: load the exported churn model and score customers."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence, Union

import joblib
import pandas as pd

from .preprocess import EXPLAIN_GROUPS, RAW_FEATURES

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "churn_model.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

CustomerData = Union[Mapping, Sequence[Mapping], pd.DataFrame]


@lru_cache(maxsize=1)
def load_model():
    """Load (once) the exported scikit-learn pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH.name} not found. Run Customer_Churn_Prediction.ipynb first "
            "to train and export the model."
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    """Load (once) threshold, metrics and input definitions saved by the notebook."""
    with open(METADATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def _to_frame(data: CustomerData) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    elif isinstance(data, Mapping):
        frame = pd.DataFrame([dict(data)])
    else:
        frame = pd.DataFrame(list(data))
    missing = [c for c in RAW_FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")
    return frame.reset_index(drop=True)


def risk_level(score: float, threshold: float) -> str:
    """Translate a score into Low / Medium / High relative to the decision threshold."""
    if score >= threshold:
        return "High"
    if score >= threshold * 0.6:
        return "Medium"
    return "Low"


def inference(data: CustomerData) -> pd.DataFrame:
    """Score one or many customers.

    Parameters
    ----------
    data : dict, list of dicts or DataFrame with the raw customer columns
        (``customerID`` / ``Churn`` columns, if present, are ignored).

    Returns
    -------
    DataFrame with ``churn_score`` (0-1), ``prediction`` (1 = will churn),
    ``label`` and ``risk_level`` - one row per input customer.
    """
    frame = _to_frame(data)
    model = load_model()
    threshold = load_metadata()["threshold"]

    scores = model.predict_proba(frame[RAW_FEATURES])[:, 1]
    result = pd.DataFrame({"churn_score": scores})
    result["prediction"] = (result["churn_score"] >= threshold).astype(int)
    result["label"] = result["prediction"].map({1: "Likely to churn", 0: "Likely to stay"})
    result["risk_level"] = [risk_level(s, threshold) for s in scores]
    return result


def explain(customer: Mapping) -> pd.DataFrame:
    """Which attributes push this customer's score up or down?

    Model-agnostic "what if" explanation: each attribute (or group of related
    attributes) is replaced by a typical value from the training data and the
    change in the churn score is measured.

    Returns a DataFrame sorted by absolute impact with the columns
    ``factor``, ``value`` (the customer's value) and ``impact`` (positive =
    raises churn risk compared to a typical customer).
    """
    meta = load_metadata()
    reference = meta["reference_values"]
    model = load_model()
    base = _to_frame(customer)[RAW_FEATURES]
    row = base.iloc[0]

    variants = [row]
    for columns in EXPLAIN_GROUPS.values():
        changed = row.copy()
        for col in columns:
            changed[col] = reference[col]
        variants.append(changed)
    frame = pd.DataFrame(variants).reset_index(drop=True)
    scores = model.predict_proba(frame)[:, 1]

    records = []
    for (factor, columns), alt_score in zip(EXPLAIN_GROUPS.items(), scores[1:]):
        if len(columns) > 1:
            value = f"{int(row['tenure'])} months"
        else:
            value = row[columns[0]]
            value = int(value) if columns[0] == "SeniorCitizen" else value
            if columns[0] == "MonthlyCharges":
                value = f"${value:,.2f}"
        records.append({"factor": factor, "value": str(value), "impact": float(scores[0] - alt_score)})
    out = pd.DataFrame(records)
    return out.reindex(out["impact"].abs().sort_values(ascending=False).index).reset_index(drop=True)
