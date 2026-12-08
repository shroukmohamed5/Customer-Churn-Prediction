"""Customer Churn Predictor - Streamlit app.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from model.predict import explain, inference, load_metadata
from model.preprocess import RAW_FEATURES

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
SAMPLE_CSV = ROOT / "data" / "sample_customers.csv"

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1250px;}
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.18);
        padding: 0.8rem 1rem; border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ model data
try:
    META = load_metadata()
except FileNotFoundError:
    st.error(
        "Model files not found. Run **Customer_Churn_Prediction.ipynb** first - "
        "it trains the model and exports `model/churn_model.pkl` and `model/model_metadata.json`."
    )
    st.stop()

THRESHOLD = META["threshold"]
CATS = META["categories"]
RANGES = META["numeric_ranges"]

RETENTION_IDEAS = {
    "Contract type": "Offer a discounted 1- or 2-year contract - month-to-month customers are the most mobile.",
    "Tenure & total charges": "Early-life care: a welcome call or onboarding offer in the first months, when most churn happens.",
    "Internet service": "Check fibre-optic quality and price; consider a price-match or speed upgrade.",
    "Payment method": "Encourage a switch to automatic payment with a small bill credit.",
    "Monthly charges": "Review the plan - a cheaper bundle or a loyalty discount may keep the customer.",
    "Tech support": "Include Tech Support free for a few months.",
    "Online security": "Include Online Security free for a few months.",
    "Online backup": "Offer Online Backup as part of a bundle.",
    "Paperless billing": "Make sure invoices are clear - paperless customers churn slightly more.",
}


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📉 Churn Predictor")
    st.write(
        "Estimates how likely a telecom customer is to leave, so the retention team "
        "can act **before** the customer is gone."
    )
    st.divider()
    st.caption("MODEL")
    st.write(f"**{META['model_name']}** (tuned, class-weighted)")
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC", f"{META['test_metrics']['roc_auc']:.3f}")
    c2.metric("Recall", f"{META['test_metrics']['recall']:.0%}")
    st.caption(
        f"Metrics on a held-out test set. Decision threshold: **{THRESHOLD:.2f}** "
        "(chosen to maximise F1)."
    )
    st.divider()
    st.caption(
        "Dataset: IBM Telco Customer Churn (7,043 customers). "
        "Built by [Shrouk Mohamed](https://github.com/shroukmohamed5)."
    )

st.title("Customer Churn Prediction")
st.write(
    "Describe a customer - or upload a file with many customers - and get a churn risk score, "
    "the factors behind it, and ideas for keeping them."
)

tab_single, tab_batch, tab_insights = st.tabs(
    ["👤 Single customer", "📄 Batch (CSV)", "📊 Model insights"]
)


# -------------------------------------------------------------- single customer
def pick(label: str, col: str, options: list, profile: dict, suffix: str, disabled=False, help=None):
    """Selectbox whose default comes from the chosen profile."""
    value = profile.get(col)
    index = options.index(value) if value in options else 0
    return st.selectbox(label, options, index=index, key=f"{col}|{suffix}", disabled=disabled, help=help)


def yes_no_options(base: list) -> list:
    return [o for o in base if o in ("No", "Yes")] or ["No", "Yes"]


with tab_single:
    profiles = {"Most common profile": META["reference_values"], **META["samples"]}
    profile_name = st.selectbox(
        "Quick start", list(profiles), help="Load an example customer, then change any field."
    )
    profile = profiles[profile_name]
    sfx = profile_name  # widget keys depend on the profile, so switching resets the form

    col_a, col_b, col_c = st.columns(3, gap="large")

    with col_a:
        st.subheader("Customer")
        gender = pick("Gender", "gender", ["Female", "Male"], profile, sfx)
        senior = st.selectbox(
            "Senior citizen", ["No", "Yes"], index=int(profile.get("SeniorCitizen", 0)), key=f"senior|{sfx}"
        )
        partner = pick("Has a partner", "Partner", ["No", "Yes"], profile, sfx)
        dependents = pick("Has dependents", "Dependents", ["No", "Yes"], profile, sfx)
        tenure = st.slider(
            "Tenure (months with the company)", 0, 72, int(profile.get("tenure", 12)), key=f"tenure|{sfx}"
        )

    with col_b:
        st.subheader("Services")
        phone = pick("Phone service", "PhoneService", ["Yes", "No"], profile, sfx)
        no_phone = phone == "No"
        lines = pick(
            "Multiple lines", "MultipleLines",
            ["No phone service"] if no_phone else ["No", "Yes"],
            profile, f"{sfx}|{no_phone}", disabled=no_phone,
        )
        internet = pick("Internet service", "InternetService", ["DSL", "Fiber optic", "No"], profile, sfx)
        no_net = internet == "No"
        addon_opts = ["No internet service"] if no_net else ["No", "Yes"]
        addons = {}
        for col, label in [
            ("OnlineSecurity", "Online security"), ("OnlineBackup", "Online backup"),
            ("DeviceProtection", "Device protection"), ("TechSupport", "Tech support"),
            ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies"),
        ]:
            addons[col] = pick(label, col, addon_opts, profile, f"{sfx}|{no_net}", disabled=no_net)

    with col_c:
        st.subheader("Contract & billing")
        contract = pick("Contract", "Contract", ["Month-to-month", "One year", "Two year"], profile, sfx)
        paperless = pick("Paperless billing", "PaperlessBilling", ["Yes", "No"], profile, sfx)
        payment = pick("Payment method", "PaymentMethod", CATS["PaymentMethod"], profile, sfx)
        monthly = st.number_input(
            "Monthly charges ($)",
            min_value=float(int(RANGES["MonthlyCharges"]["min"])),
            max_value=float(int(RANGES["MonthlyCharges"]["max"]) + 1),
            value=float(profile.get("MonthlyCharges", 65.0)),
            step=1.0,
            key=f"monthly|{sfx}",
        )
        total = round(tenure * monthly, 2)
        st.metric("Estimated total charges", f"${total:,.2f}", help="Tenure x monthly charges.")

    customer = {
        "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": lines,
        "InternetService": internet, **addons, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
    }

    st.divider()
    result = inference(customer).iloc[0]
    score = float(result["churn_score"])

    st.subheader("Prediction")
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn risk score", f"{score:.0%}")
    m2.metric("Decision", result["label"])
    m3.metric("Risk level", result["risk_level"])
    st.progress(min(max(score, 0.0), 1.0))
    st.caption(
        f"The customer is flagged when the score reaches {THRESHOLD:.0%}. The score is a relative "
        "risk ranking (the model is class-weighted), not an exact probability."
    )

    if result["risk_level"] == "High":
        st.error("**High risk** - this customer looks like the ones who typically leave.")
    elif result["risk_level"] == "Medium":
        st.warning("**Medium risk** - worth keeping an eye on.")
    else:
        st.success("**Low risk** - this customer looks stable.")

    drivers = explain(customer)
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown("##### What drives this score?")
        top = drivers.head(8).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        colors = ["#E45756" if v > 0 else "#54A24B" for v in top["impact"]]
        ax.barh([f"{f}: {v}" for f, v in zip(top["factor"], top["value"])], top["impact"] * 100, color=colors)
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_xlabel("effect on churn score vs. a typical customer (percentage points)")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Red raises the risk, green lowers it.")

    with right:
        st.markdown("##### Ideas to keep this customer")
        if result["risk_level"] == "Low":
            st.write("No action needed - nothing in this profile stands out as a risk.")
        else:
            ideas = [
                RETENTION_IDEAS[f]
                for f, imp in zip(drivers["factor"], drivers["impact"])
                if imp > 0.02 and f in RETENTION_IDEAS
            ][:3]
            if ideas:
                for idea in ideas:
                    st.markdown(f"- {idea}")
                st.caption("Rule-based suggestions tied to the biggest risk factors, not causal estimates.")
            else:
                st.write("No single factor dominates; consider a general loyalty check-in.")


# ------------------------------------------------------------------ batch tab
with tab_batch:
    st.subheader("Score many customers at once")
    st.write(
        "Upload a CSV with the same columns as the Telco dataset "
        f"({len(RAW_FEATURES)} customer columns; `customerID` is optional)."
    )

    use_sample = False
    if SAMPLE_CSV.exists():
        top_l, top_r = st.columns([1, 3])
        top_l.download_button(
            "Download sample file", SAMPLE_CSV.read_bytes(), "sample_customers.csv", "text/csv"
        )
        use_sample = top_r.checkbox("Use the bundled sample file (50 customers)")

    upload = st.file_uploader("CSV file", type="csv")

    data = None
    if upload is not None:
        try:
            data = pd.read_csv(upload)
        except Exception as exc:  # noqa: BLE001 - show any parsing problem to the user
            st.error(f"Could not read the file: {exc}")
    elif use_sample:
        data = pd.read_csv(SAMPLE_CSV)

    if data is not None:
        missing = [c for c in RAW_FEATURES if c not in data.columns]
        if missing:
            st.error("Missing column(s): " + ", ".join(missing))
        else:
            scored = inference(data)
            out = data.copy()
            if "customerID" not in out.columns:
                out.insert(0, "customerID", [f"row {i + 1}" for i in range(len(out))])
            out = out.assign(**scored.to_dict(orient="list"))
            flagged = int(scored["prediction"].sum())

            k1, k2, k3 = st.columns(3)
            k1.metric("Customers", f"{len(out):,}")
            k2.metric("Flagged as likely to churn", f"{flagged:,}")
            k3.metric("Share flagged", f"{flagged / len(out):.0%}")

            view = out[["customerID", "churn_score", "label", "risk_level"] +
                       [c for c in ["tenure", "Contract", "MonthlyCharges", "InternetService"] if c in out.columns]]
            st.dataframe(
                view.sort_values("churn_score", ascending=False),
                width="stretch",
                hide_index=True,
                column_config={
                    "churn_score": st.column_config.ProgressColumn(
                        "Churn score", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )
            st.download_button(
                "Download results (CSV)",
                out.to_csv(index=False).encode("utf-8"),
                "churn_predictions.csv",
                "text/csv",
                type="primary",
            )


# --------------------------------------------------------------- insights tab
with tab_insights:
    st.subheader("How good is the model?")
    tm = META["test_metrics"]
    cols = st.columns(6)
    for col, (name, key) in zip(
        cols,
        [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Recall", "recall"),
         ("Precision", "precision"), ("F1", "f1"), ("Accuracy", "accuracy")],
    ):
        col.metric(name, f"{tm[key]:.2f}")

    cm = META["confusion_matrix"]
    st.write(
        f"On {sum(cm.values()):,} unseen customers the model caught **{cm['tp']}** of "
        f"{cm['tp'] + cm['fn']} churners ({cm['tp'] / (cm['tp'] + cm['fn']):.0%}) and raised "
        f"**{cm['fp']}** false alarms."
    )

    img_l, img_r = st.columns(2, gap="large")
    for target, name, caption in [
        (img_l, "07_evaluation_curves.png", "Confusion matrix, ROC and precision-recall curves (test set)"),
        (img_r, "08_permutation_importance.png", "Most influential features (permutation importance)"),
    ]:
        if (ASSETS / name).exists():
            target.image(str(ASSETS / name), caption=caption, width="stretch")

    st.markdown("##### Models compared (test set, default 0.5 threshold)")
    st.dataframe(
        pd.DataFrame(META["model_comparison"]).set_index("model").round(3),
        width="stretch",
    )

    with st.expander("Exploratory analysis"):
        for name, caption in [
            ("03_churn_rate_by_category.png", "Churn rate by category"),
            ("05_imbalance_strategies.png", "Handling class imbalance: none vs. class weights vs. SMOTE"),
        ]:
            if (ASSETS / name).exists():
                st.image(str(ASSETS / name), caption=caption, width="stretch")

    with st.expander("Technical details"):
        st.json(
            {
                "algorithm": META["model_name"],
                "hyper-parameters": META["best_params"],
                "decision_threshold": THRESHOLD,
                "training_rows": META["trained_on_rows"],
                "library_versions": META["versions"],
            }
        )
