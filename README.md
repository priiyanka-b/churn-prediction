# Telecom Customer Churn Prediction

[![tests](https://github.com/priiyanka-b/churn-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/priiyanka-b/churn-prediction/actions/workflows/tests.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A logistic-regression churn model on the IBM Telco dataset (7,043 customers, 26.5% churn), served through a small Flask web app. Fill in a customer's profile and it returns a churn probability and a High or Low risk label. A Power BI file (`churn_analysis.pbix`) is included for reporting.

## Results

Held-out test set (20% stratified split, `random_state=42`):

| Metric | Value |
|---|---|
| ROC-AUC | 0.842 |
| PR-AUC | 0.633 (a model with no skill scores 0.265, the churn rate) |
| Churn recall / precision at 0.5 | 0.78 / 0.50 |

The model uses `class_weight="balanced"`, so it favours catching churners over avoiding false alarms. Accuracy (0.74) is not the number to look at here.

## How it works

1. `train_model.py` loads `tele_data.csv`, fills the 11 blank `TotalCharges` values (customers with tenure 0) with 0, and splits the data.
2. One scikit-learn `Pipeline` does the preprocessing and the model: `StandardScaler` on the numeric columns, `OneHotEncoder` on the categorical ones, then `LogisticRegression`. Saving a single pipeline file keeps preprocessing identical at training and prediction time.
3. `app.py` shows a form for all 18 customer fields. Total charges are estimated as tenure × monthly charges. A probability of 0.6 or more is labelled High risk.
4. The model file is generated, not committed. The app trains it on first start if it is missing.

## Run locally

```bash
pip install -r requirements.txt
python train_model.py     # prints test metrics, saves churn_pipeline.joblib
python app.py             # http://localhost:5000
```

Tests: `pip install -r requirements-dev.txt && pytest -q`

## Limitations

- One train/test split and no hyperparameter search. Logistic regression is a deliberate, interpretable baseline; tree-based models would likely do somewhat better.
- The 0.6 risk threshold is a fixed choice, not tuned to retention costs.
- Total charges in the form are an estimate, so the prediction assumes a constant monthly bill.
- `churn_analysis.pbix` is a standalone Power BI report on the dataset. It is not wired to the app.

## Connect

**LinkedIn:** [Priyanka Bharwani](https://www.linkedin.com/in/priyanka-bharwani-4988322b9)
