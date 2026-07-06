# MarketPulse — Retail Sales & Customer Conversion Analytics

An end-to-end machine learning platform combining **regression** and **classification** to answer two business questions from a single retail customer dataset:

1. **How much revenue will this customer generate?** — Linear Regression
2. **Will this customer purchase the product?** — Logistic Regression

## Project overview

MarketPulse takes a synthetic retail/customer analytics dataset (8,060 records) and builds a full supervised learning workflow: data preprocessing, EDA, feature engineering, model training (from-scratch NumPy implementations alongside Scikit-Learn), regularization, hyperparameter tuning, model interpretation, and a Streamlit dashboard for interactive predictions.

## Setup

```bash
pip install -r requirements.txt
```

To run the dashboard:

```bash
cd streamlit
streamlit run app.py
```

## Folder structure

```
MarketPulse/
├── data/                   # raw and processed datasets, train/val/test splits
├── notebooks/               # phase-by-phase Jupyter notebooks
├── models/                   # saved models (.pkl), scalers, feature lists, comparison tables
├── streamlit/                # app.py — the interactive dashboard
├── requirements.txt
└── README.md
```

## Dataset

Synthetic retail customer dataset with 12 features including Age, Gender, Income, Occupation, City, Previous Purchases, Website Visits, Time on Website, Marketing Campaign Response, and Product Category. Supports two targets:

- **Regression target:** Purchase_Amount (continuous)
- **Classification target:** Purchased (Yes/No)

## Methodology

- **Preprocessing:** median imputation for missing values, log transformation for skewed features (Income, Purchase_Amount), label encoding for binary categories, one-hot encoding for multi-class categories, StandardScaler for numeric features, 70/15/15 train/validation/test split.
- **Feature engineering:** Purchase_Frequency, Visit_Frequency, Customer_Lifetime_Score, Engagement_Score. Avg_Purchase_Value was engineered but discarded after identifying data leakage.
- **Regression:** Linear Regression (Scikit-Learn + from-scratch NumPy with Gradient Descent), compared against Ridge, Lasso, and ElasticNet.
- **Classification:** Logistic Regression (Scikit-Learn), tuned via GridSearchCV, benchmarked against Random Forest to validate the model's performance ceiling.

## Results

| Model | Metric | Score |
|---|---|---|
| Ridge Regression | R² | 0.866 |
| Logistic Regression (tuned) | Accuracy | 75.9% |
| Logistic Regression (tuned) | Precision | 77.0% |
| Logistic Regression (tuned) | Recall | 74.6% |
| Logistic Regression (tuned) | F1 | 0.757 |
| Logistic Regression (tuned) | ROC-AUC | 0.840 |

Feature importance now aligns with real-world intuition: Previous_Purchases is the strongest predictor of purchase likelihood (odds ratio ≈ 2.6), ahead of Marketing_Campaign_Response (odds ratio ≈ 1.4) and Income. Verified through targeted test cases — e.g. a high-income customer with low engagement is correctly predicted as unlikely to purchase, while a customer with strong purchase history and engagement is predicted as highly likely to purchase, regardless of income level.

## Key findings

- Purchase history (Previous_Purchases) is the single strongest predictor of purchase likelihood, followed by marketing campaign response and customer engagement metrics — a high income alone, without engagement, does not reliably predict a purchase.
- No meaningful multicollinearity was found among input features.
- Customer_Lifetime_Score (an engineered feature) ranked among the strongest predictors in both models, validating the feature engineering step.
- A subtle double-scaling bug was identified during Streamlit integration testing (features were being standardized twice across two separate pipeline stages) and resolved by consolidating to a single scaling step, fit once on the fully-engineered feature set.

## Dashboard

The Streamlit app (`streamlit/app.py`) provides seven pages: Home, Dataset Explorer, Preprocessing, Exploratory Analysis, Regression Module (predict purchase amount), Classification Module (predict purchase likelihood), and Model Comparison.