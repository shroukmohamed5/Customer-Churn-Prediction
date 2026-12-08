# Team Contributions

| Member | GitHub | Contributions |
|---|---|---|
| **Shrouk Mohamed** | [@shroukmohamed5](https://github.com/shroukmohamed5) | Everything listed below |

## Detailed breakdown

**Data & analysis**
- Data loading, quality checks (blank `TotalCharges` for new customers, duplicates, types)
- Exploratory data analysis: class balance, numeric distributions, churn rate by category, correlations
- Written conclusions for each plot

**Preprocessing & feature engineering** (`model/preprocess.py`)
- Cleaning rules, engineered features (`n_addons`, `avg_monthly_spend`, `charge_gap`, `autopay`, `tenure_group`)
- Scikit-learn pipeline shared by training and inference (no train/serve mismatch)

**Modelling & evaluation** (`Customer_Churn_Prediction.ipynb`)
- Baselines, comparison of 3 algorithms x 3 imbalance strategies (none / class weights / SMOTE) with stratified 5-fold CV
- Hyper-parameter search, model selection rule, decision-threshold tuning on out-of-fold predictions
- Final evaluation on a held-out test set, permutation importance, error analysis
- Model and metadata export

**Application** (`app.py`, `model/predict.py`)
- Streamlit UI: single-customer form with quick-start examples, batch CSV scoring with download, model insights tab
- Model-agnostic "what drives this score" explanation and rule-based retention ideas
- Inference API (`inference()`, `explain()`)

**Engineering & documentation**
- Unit tests (`tests/`), requirements, README, project structure, GitHub / Streamlit Cloud setup
