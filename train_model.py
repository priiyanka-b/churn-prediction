"""Train the churn model, report held-out metrics and save one pipeline file.

Usage: python train_model.py
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "tele_data.csv"
MODEL_PATH = "churn_pipeline.joblib"
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path).drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Blank TotalCharges are brand-new customers (tenure 0); they have been billed nothing yet.
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    y = df.pop("Churn").map({"Yes": 1, "No": 0})
    return df, y


def build_pipeline(X):
    categorical = [c for c in X.columns if c not in NUMERIC]
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline([("prep", prep), ("model", model)])


def train(path=DATA_PATH, model_path=MODEL_PATH, verbose=True):
    X, y = load_data(path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipe = build_pipeline(X).fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "churn_rate": float(y.mean()),
    }
    if verbose:
        print(f"Test ROC-AUC: {metrics['roc_auc']:.3f}")
        print(f"Test PR-AUC:  {metrics['pr_auc']:.3f} (a model with no skill scores {metrics['churn_rate']:.3f})")
        print(classification_report(y_test, proba >= 0.5, target_names=["stay", "churn"]))

    joblib.dump(pipe, model_path)
    if verbose:
        print(f"Saved {model_path}")
    return pipe, metrics


if __name__ == "__main__":
    train()
