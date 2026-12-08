# 📉 Customer Churn Prediction

Predict which telecom customers are about to leave, explain why, and suggest how to keep them - delivered as a Jupyter notebook (full ML pipeline) and an interactive **Streamlit** app.

> **Live demo:** _not deployed yet_ - see [Deploy on Streamlit Cloud](#deploy-on-streamlit-cloud-optional) (takes about two minutes).

## What it does

- **Single customer** - fill in a customer's profile (or load an example) and instantly get a churn risk score, a Likely-to-churn / Likely-to-stay decision, a Low/Medium/High risk level, a chart of the factors pushing the score up or down, and rule-based retention ideas.
- **Batch (CSV)** - upload a file with many customers, get every customer scored and ranked, and download the results.
- **Model insights** - test-set metrics, confusion matrix, ROC / PR curves, feature importance and the comparison of the models that were tried.

## Results

Evaluated on a stratified hold-out test set of 1,409 customers (20 %) that was never used for tuning, model selection or threshold choice.

| Metric | Value |
|---|---|
| ROC-AUC | **0.846** |
| PR-AUC | 0.656 |
| Recall (churners caught) | 0.709 |
| Precision (flagged who really leave) | 0.569 |
| F1 | 0.631 |
| Accuracy | 0.780 |

The model catches about **7 in 10 churners**. For reference, "always predict *stay*" scores 73.5 % accuracy and finds none of them.

| Evaluation | Feature importance |
|---|---|
| ![curves](assets/07_evaluation_curves.png) | ![importance](assets/08_permutation_importance.png) |

**Main churn drivers:** contract type (month-to-month is by far the riskiest), tenure (the first year is critical), internet service type (fibre optic), online security / tech support and payment method.

## Approach in short

1. **EDA** - 26.5 % of customers churn (imbalanced); blank `TotalCharges` belong to brand-new customers (tenure 0) and are set to 0.
2. **Feature engineering** - number of add-on services, average monthly spend, recent price change, auto-pay flag, tenure bucket.
3. **Imbalance** - compared *no handling*, *class weights* and *SMOTE* for Logistic Regression, Random Forest and Hist Gradient Boosting (5-fold CV). Class weights lifted recall from about 50-54 % to 74-80 % at the same ROC-AUC.
4. **Tuning** - grid / randomised search (ROC-AUC objective, SMOTE switchable in the search).
5. **Selection** - the three tuned models were statistically tied (CV ROC-AUC 0.846-0.849); a pre-defined tie-break rule picked the **Random Forest**.
6. **Threshold** - chosen at **0.59** by maximising F1 on out-of-fold predictions.
7. **Export** - the *whole* pipeline (cleaning, features, encoding, model) is saved as one file, so the app feeds raw customer fields straight into the model.

> The score is a *risk ranking*. Because the model is class-weighted it should not be read as an exact probability.

## Project structure

```
customer-churn-prediction/
├── app.py                              # Streamlit entry point
├── Customer_Churn_Prediction.ipynb     # EDA, preprocessing, training, evaluation, export
├── model/
│   ├── __init__.py
│   ├── preprocess.py                   # cleaning + feature engineering + sklearn pipeline
│   ├── predict.py                      # inference() and explain()
│   ├── churn_model.pkl                 # exported model (full pipeline)
│   └── model_metadata.json             # threshold, metrics, input definitions
├── data/
│   ├── Telco-Customer-Churn.csv        # dataset
│   └── sample_customers.csv            # 50 customers for the batch tab demo
├── assets/                             # figures produced by the notebook
├── tests/test_predict.py               # unit tests
├── requirements.txt                    # app dependencies
├── requirements-notebook.txt           # extra packages to re-run the notebook
├── CONTRIBUTIONS.md
└── README.md
```

## How to run locally

```bash
# 1. Get the code
git clone https://github.com/shroukmohamed5/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Create an environment (Python 3.11+; tested with 3.12)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install the app dependencies
pip install -r requirements.txt

# 4. Start the app
streamlit run app.py
```

The app opens at <http://localhost:8501>. The trained model is already included, so no training is needed.

**Re-train / explore the notebook (optional)**

```bash
pip install -r requirements-notebook.txt
jupyter notebook Customer_Churn_Prediction.ipynb     # run from the project root
```

Running the notebook end to end (about 3 minutes) regenerates `model/churn_model.pkl`, `model/model_metadata.json` and the figures in `assets/`.

**Run the tests**

```bash
pytest
```

**Use the model from Python**

```python
from model.predict import inference

inference({
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 3,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0, "TotalCharges": 210.0,
})
```

## Dataset

**IBM Telco Customer Churn** - 7,043 customers, 19 features (demographics, subscribed services, contract and billing details) and the `Churn` label. Source: [IBM sample data sets](https://github.com/IBM/telco-customer-churn-on-icp4d) (also available on Kaggle as *Telco Customer Churn*). A copy is included in `data/`.

## Deploy on Streamlit Cloud (optional)

1. Push this repository to a **public** GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose the repository and branch, and set the main file path to `app.py`.
4. Click **Deploy**, then paste the public URL at the top of this README.

## Limitations & next steps

- Single snapshot of customers: no time dimension and no behavioural signals (complaints, usage, network quality).
- The score is not calibrated; adding probability calibration would make it usable as a true probability.
- The retention ideas are simple rules tied to the main risk factors, not causal estimates.
- Next: add behavioural data, calibrate probabilities and monitor drift after deployment.

## Author

**Shrouk Mohamed** - [GitHub @shroukmohamed5](https://github.com/shroukmohamed5). See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
