# 📉 Telecom Customer Churn Prediction

A machine learning project that predicts whether a telecom customer is likely to churn, paired with an interactive Flask web app and a Power BI dashboard for business reporting.

---

## 🔍 Problem Statement

Customer churn is one of the most costly problems in the telecom industry. Acquiring a new customer costs 5–7x more than retaining an existing one. This project builds a predictive model to identify at-risk customers early so the business can take proactive retention action.

---

## 🗂 Project Structure

```
churn-prediction/
├── tele_data.csv          # Telecom customer dataset
├── train_model.py         # Data cleaning, feature engineering, model training
├── app.py                 # Flask web application for live predictions
├── churn_model.pkl        # Saved Logistic Regression model
├── scaler.pkl             # Saved StandardScaler
├── features.pkl           # Saved feature column names
├── churn_analysis.pbix    # Power BI dashboard
├── templates/             # HTML templates for Flask app
└── requirements.txt       # Python dependencies
```

---

## ⚙️ How It Works

1. **Data Cleaning** — Removed customerID, handled missing TotalCharges, encoded target variable
2. **Feature Engineering** — One-hot encoded all categorical columns using `pd.get_dummies`
3. **Model Training** — Logistic Regression with `class_weight='balanced'` to handle class imbalance
4. **Scaling** — StandardScaler applied before model training
5. **Deployment** — Flask app loads saved model artifacts and serves predictions via a web form

---

## 🛠 Tech Stack

- **Python** — pandas, scikit-learn, joblib, Flask
- **Model** — Logistic Regression (sklearn)
- **BI** — Power BI (`churn_analysis.pbix`)
- **Deployment** — Flask

---

## 🚀 Run Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model (generates .pkl files)
python train_model.py

# Start the Flask app
python app.py
```

Then open `http://localhost:5000` in your browser.

---

## 📊 Model Highlights

- Used `class_weight='balanced'` since churners are a minority class — accuracy alone is misleading here
- Saved scaler and feature list alongside model to ensure consistent preprocessing at inference time
- Power BI dashboard built on top of prediction outputs for business-level reporting

---

## 📌 Key Learnings

- Importance of handling class imbalance in churn datasets
- Why you must save the scaler separately — not just the model
- How to bridge ML predictions with business dashboards

---

## 🔗 Connect

**LinkedIn:** [Priyanka Bharwani](https://www.linkedin.com/in/priyanka-bharwani-4988322b9)
