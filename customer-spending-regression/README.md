# Customer Next-Month Spending Prediction — Regression

**Tuwaiq Academy — Building and Developing AI Models Bootcamp**
Supervised Learning Assignment — Regression Project

## Problem Statement

An e-commerce company wants to estimate **how much each customer will spend next month (October 2026)**.
The prediction is made at the end of **2026-09-30**, using only information available on that date.
The target is a continuous amount in Saudi Riyals (SAR), so this is a **regression** problem.

## Dataset Description

| File | One row = | Size | Main columns |
|---|---|---|---|
| `customer_profiles_challenge.csv` | one customer | 420 rows | city, loyalty tier, age, household size, income, preferred channel, registration date |
| `customer_transactions_challenge.csv` | one order | 4,887 rows | order date, quantity, subtotal, discount, shipping fee, refund, order status, category |

| Window | Dates | Used for |
|---|---|---|
| History | 2026-06-01 → 2026-09-30 | Features (X) |
| Target | 2026-10-01 → 2026-10-31 | Target (y) only |

The modeling table does not exist in the raw data. It is built in the notebook: **one row per customer** with historical features and the October target.

## Project Workflow

1. **EDA** — missing values, duplicates, invalid values, inconsistent labels, distributions, correlation with the target.
2. **Data preprocessing**
   - Parsed 3 date formats; dropped 20 orders with no date (to avoid leakage between history and target).
   - Removed exact duplicates, duplicated order IDs, impossible quantities/prices, and two extreme entry errors (22,000 and 15,000 SAR).
   - Cleaned city / loyalty tier / status labels; invalid ages and household sizes set to missing.
   - **Net order spend** = `max(0, subtotal − discount + shipping − refund)`, and 0 for cancelled orders.
   - **Target** `october_net_spend` = total October net spend per customer (0 if no October orders).
3. **Feature engineering** (June–September only): RFM (`frequency`, `monetary`, `recency_days`), `avg_order_value`, `discount_rate`, `return_rate`, `cancel_rate`, `num_categories`, `spend_last_30d`, `customer_tenure_days`, plus profile features. One-Hot encoding for city and channel; ordinal encoding for loyalty tier.
4. **Feature selection** — VIF check on the training set: `avg_order_value` overlaps with `monetary`. Both feature sets (with and without it) were tested for every model, and cross-validation decided.
5. **Model implementation** — `Pipeline` (median imputation → StandardScaler → model) + `GridSearchCV` with **5-fold CV on the training set**, scored by **MAE**. Train/test split: 80/20, `random_state=42`. The test set is used only once, at the end.
6. **Model comparison, best model, and feature importance** (Linear Regression coefficients + permutation importance for all models).

## Model Comparison

| Model | Feature set | CV MAE (validation) | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|
| **SVR** | all | **245.4** | **175.4** | **242.0** | **0.478** |
| Random Forest | all | 259.7 | 208.6 | 263.5 | 0.381 |
| KNN | all | 262.3 | 208.4 | 274.1 | 0.330 |
| Gradient Boosting | all | 263.0 | 204.1 | 259.1 | 0.402 |
| Decision Tree | selected | 263.0 | 204.6 | 265.9 | 0.370 |
| Linear Regression (baseline) | selected | 273.4 | 201.4 | 262.0 | 0.388 |

## Best Model

**Support Vector Regressor (SVR)** — `kernel="linear"`, `C=10`, `epsilon=100`, all 23 features.

- Test **MAE 175.4 SAR** (−12.9% vs. Linear Regression), **RMSE 242.0**, **R² 0.478**.
- **Why it performed better:** Linear Regression minimizes squared errors, so a few very high spenders pull it strongly. SVR penalizes errors linearly outside an ε-tube (100 SAR), so extreme customers have less influence and small errors are ignored. The relationship between past and future spending is mostly linear, so the linear kernel was enough; non-linear models (trees, KNN) did not find extra patterns that generalize on 336 training customers.

## Conclusion

- **SVR** is the best model for predicting next-month customer spending on this dataset.
- **Past spending** (`monetary`, `spend_last_30d`, `avg_order_value`) is the most important information for every model.
- Feature selection should be validated per model: removing a correlated feature helped Linear Regression but not the tree-based models or SVR.

## Repository Structure

```
├── README.md
├── regression.ipynb                       # full analysis and models
├── customer_profiles_challenge.csv        # raw customer data
└── customer_transactions_challenge.csv    # raw transaction data
```

## How to Run

Requirements: Python 3, `pandas`, `numpy`, `matplotlib`, `scikit-learn`.
Open `regression.ipynb` (Jupyter or Google Colab) with the two CSV files in the same folder, then run all cells.
