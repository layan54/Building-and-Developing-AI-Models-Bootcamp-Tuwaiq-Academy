# Customer High-Spender Prediction — Classification

**Tuwaiq Academy — Building and Developing AI Models Bootcamp**
Supervised Learning Assignment — Classification Project

## Problem Statement

An e-commerce company wants to know **whether each customer will become a high spender next month (October 2026)**.
A customer is a high spender if their October net spending is **250 SAR or more**:
`high_spender_next_month = 1 if october_net_spend >= 250 else 0`.
The prediction is made at the end of **2026-09-30**, using only information available on that date, so this is a **binary classification** problem.

## Dataset Description

| File | One row = | Size | Main columns |
|---|---|---|---|
| `customer_profiles_challenge.csv` | one customer | 420 rows | city, loyalty tier, age, household size, income, preferred channel, registration date |
| `customer_transactions_challenge.csv` | one order | 4,887 rows | order date, quantity, subtotal, discount, shipping fee, refund, order status, category |

| Window | Dates | Used for |
|---|---|---|
| History | 2026-06-01 → 2026-09-30 | Features (X) |
| Target | 2026-10-01 → 2026-10-31 | Target (y) only |

The modeling table does not exist in the raw data. It is built in the notebook: **one row per customer** with historical features and the October target. The classes are almost balanced (48% high spenders).

## Project Workflow

1. **EDA** — missing values, duplicates, invalid values, inconsistent labels, distributions, class balance, correlation with the target.
2. **Data preprocessing**
   - Parsed 3 date formats; dropped 20 orders with no date (to avoid leakage between history and target).
   - Removed exact duplicates, duplicated order IDs, impossible quantities/prices, and two extreme entry errors (22,000 and 15,000 SAR).
   - Cleaned city / loyalty tier / status labels; invalid ages and household sizes set to missing.
   - **Net order spend** = `max(0, subtotal − discount + shipping − refund)`, and 0 for cancelled orders.
   - **Target** = 1 if October net spend ≥ 250 SAR, else 0 (customers with no October orders are class 0). `october_net_spend` is never used as a feature.
3. **Feature engineering** (June–September only): RFM (`frequency`, `monetary`, `recency_days`), `avg_order_value`, `discount_rate`, `return_rate`, `cancel_rate`, `num_categories`, `spend_last_30d`, `months_above_250`, `active_months`, `spend_trend`, `customer_tenure_days`, plus profile features. One-Hot encoding for city and channel; ordinal encoding for loyalty tier; `log1p` on `monetary` and `spend_last_30d`.
4. **Feature selection** — VIF check on the training set: `monetary` had VIF ≈ 15.1. Dropping `avg_order_value` was the only single drop that brought it below 10 (6.84). Both feature sets (with and without it) were tested for every model, and cross-validation decided.
5. **Model implementation** — `Pipeline` (median imputation → StandardScaler → model) + `GridSearchCV` with **5-fold stratified CV on the training set**, scored by **F1**. Train/test split: 80/20, `random_state=42`, stratified. The test set is used only once, at the end.
6. **Model comparison, best model, and feature importance** (Logistic Regression coefficients + permutation importance for all models).

## Model Comparison

| Model | Feature set | CV F1 (validation) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| **SVC** | all | **0.675** | 0.631 | 0.632 | 0.585 | 0.608 | 0.694 |
| Naive Bayes | all | 0.671 | **0.679** | **0.675** | **0.659** | **0.667** | 0.743 |
| Logistic Regression (baseline) | selected | 0.652 | 0.643 | 0.641 | 0.610 | 0.625 | **0.749** |
| Decision Tree | selected | 0.650 | 0.583 | 0.579 | 0.537 | 0.557 | 0.691 |
| KNN | selected | 0.643 | 0.607 | 0.605 | 0.561 | 0.582 | 0.677 |
| Random Forest | selected | 0.643 | 0.631 | 0.632 | 0.585 | 0.608 | 0.747 |
| Gradient Boosting | all | 0.623 | 0.631 | 0.647 | 0.537 | 0.587 | 0.727 |

Confusion matrices for all models are in the notebook.

## Best Model

**Support Vector Classifier (SVC)** — `kernel="rbf"`, `C=0.1`, `gamma=0.1`, `class_weight="balanced"`, all features.

- Selected because it had the **highest validation F1** (0.675).
- **Why:** a small `C` with `class_weight="balanced"` builds a smooth boundary that treats both classes equally, which gave the best balance of Precision and Recall across the validation folds.
- **Test results:** F1 0.608, Accuracy 0.631, ROC-AUC 0.694. The validation advantage did not hold on the test set: SVC is slightly below Logistic Regression (F1 0.625).
- **Naive Bayes** was almost tied in validation (0.671) and performed best on the test set (F1 0.667). It was not selected, because the test set must not be used to choose the model.

## Conclusion

- **SVC** is the selected model based on validation; **Naive Bayes** generalized better on the test set.
- All models are close (test F1 0.56–0.67, ROC-AUC 0.68–0.75): the features separate high spenders from the others only partly.
- **Past spending** (`monetary`) is the strongest signal for Logistic Regression, Decision Tree, and KNN; Gradient Boosting relies mostly on recent behavior (`spend_trend`, `spend_last_30d`).
- Feature selection should be validated per model: removing `avg_order_value` helped Logistic Regression, KNN, Decision Tree, and Random Forest.

## Repository Structure

```
├── README.md
├── classification.ipynb                   # full analysis and models
├── customer_profiles_challenge.csv        # raw customer data
└── customer_transactions_challenge.csv    # raw transaction data
```

## How to Run

Requirements: Python 3, `pandas`, `numpy`, `matplotlib`, `scikit-learn`.
Open `classification.ipynb` (Jupyter or Google Colab) with the two CSV files in the same folder, then run all cells.
