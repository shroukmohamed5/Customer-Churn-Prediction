"""Basic tests for the inference layer. Run from the project root:  pytest"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.predict import explain, inference, load_metadata  # noqa: E402
from model.preprocess import RAW_FEATURES, prepare_features  # noqa: E402

META = load_metadata()
LOYAL = META["samples"]["Loyal customer (example)"]
RISKY = META["samples"]["Likely churner (example)"]


def test_output_format():
    out = inference(RISKY)
    assert list(out.columns) == ["churn_score", "prediction", "label", "risk_level"]
    assert len(out) == 1
    assert 0.0 <= out.loc[0, "churn_score"] <= 1.0


def test_risky_customer_scores_higher_than_loyal_one():
    assert inference(RISKY).loc[0, "churn_score"] > inference(LOYAL).loc[0, "churn_score"]
    assert inference(RISKY).loc[0, "prediction"] == 1
    assert inference(LOYAL).loc[0, "prediction"] == 0


def test_batch_prediction_and_extra_columns_ignored():
    frame = pd.DataFrame([RISKY, LOYAL, RISKY])
    frame["customerID"] = ["a", "b", "c"]   # ids / labels must not break anything
    frame["Churn"] = ["Yes", "No", "Yes"]
    out = inference(frame)
    assert len(out) == 3
    assert out.loc[0, "churn_score"] == pytest.approx(out.loc[2, "churn_score"])


def test_missing_column_raises_clear_error():
    broken = {k: v for k, v in RISKY.items() if k != "Contract"}
    with pytest.raises(ValueError, match="Contract"):
        inference(broken)


def test_unseen_category_does_not_crash():
    weird = dict(RISKY, PaymentMethod="Crypto wallet")
    assert 0.0 <= inference(weird).loc[0, "churn_score"] <= 1.0


def test_blank_total_charges_for_new_customers_become_zero():
    new_customer = dict(RISKY, tenure=0, TotalCharges=" ")
    features = prepare_features(pd.DataFrame([new_customer]))
    assert features.loc[0, "TotalCharges"] == 0
    assert features.loc[0, "avg_monthly_spend"] == new_customer["MonthlyCharges"]


def test_explain_covers_every_group_and_is_sorted():
    result = explain(RISKY)
    assert {"factor", "value", "impact"} <= set(result.columns)
    assert result["impact"].abs().is_monotonic_decreasing
    assert len(result) == 18


def test_schema_matches_metadata():
    assert set(META["reference_values"]) == set(RAW_FEATURES)
