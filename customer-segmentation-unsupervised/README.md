# Customer Segmentation — Unsupervised Learning

## Problem Statement

The previous projects **predicted** each customer's October spending (regression) and whether they would become a high spender (classification).
This project has **no target**. The same customers are analyzed with unsupervised learning to discover **hidden patterns**: groups of similar customers, the main dimensions of their behavior, and unusual customers.

## Dataset Description

| File | One row = | Size | Main columns |
|---|---|---|---|
| `customer_profiles_challenge.csv` | one customer | 420 rows | city, loyalty tier, age, household size, income, preferred channel, registration date |
| `customer_transactions_challenge.csv` | one order | 4,887 rows | order date, quantity, subtotal, discount, shipping fee, refund, order status, category |

The data is prepared exactly as in the classification project: **one row per customer**, with features built from **June–September 2026** orders.

## Project Workflow

1. **Data preprocessing and feature engineering** — same cleaning and features as the classification project.
2. **Data preparation**
   - Clustering uses the **12 purchase-behavior features** only: `frequency`, `monetary`, `recency_days`, `avg_order_value`, `discount_rate`, `return_rate`, `cancel_rate`, `num_categories`, `spend_last_30d`, `months_above_250`, `active_months`, `spend_trend`.
   - Profile features (age, income, city, channel, …) are used only to **describe** the clusters afterwards.
   - The targets of the previous projects (`october_net_spend`, `high_spender_next_month`) are **excluded** from clustering and only compared with the clusters at the end.
   - `log1p` on `monetary` and `spend_last_30d` (right-skewed), then `StandardScaler` (all algorithms use distances).
3. **Clustering**
   - **K-Means:** k = 2 … 10. `KneeLocator` finds the Elbow (maximum k), then the highest **Silhouette** among k = 2 … Elbow is selected.
   - **Hierarchical:** 4 linkages × k = 2 … 6. Results with a cluster smaller than 5% of customers (21) are not valid; the highest Silhouette is selected. Dendrogram with the cut line.
   - **DBSCAN:** `eps` from the k-distance plot (10th–95th percentile) × `min_samples`; same validity rule; highest Silhouette (without noise).
4. **Dimensionality reduction (PCA)** — Explained Variance Ratio, loadings of PC1/PC2, data visualized before and after PCA. PCA is treated as a **tuning option**: every algorithm is tuned again on the original data, 7 components (90% of the variance), and 2 components.
5. **Anomaly detection** — Isolation Forest (`contamination = 0.05`, justified with the anomaly-score curve).
6. **Results** — final selection, cluster profiles, and comparison with the previous projects.

## Algorithm Comparison

All results tuned with the same rules on each data version. The last Silhouette column measures every result on the **original 12 features**, so all rows are compared on the same basis.

| Algorithm | Data | Best hyperparameters | Cluster sizes | Noise | Silhouette (own space) | Silhouette (original features) |
|---|---|---|---|---|---|---|
| **Hierarchical** | **PCA (2 components)** | **`average` linkage, k=2** | **72 / 348** | **0** | **0.441** | **0.291** |
| K-Means | Original | k=2 | 175 / 245 | 0 | 0.230 | 0.230 |
| K-Means | PCA (7 components) | k=2 | 175 / 245 | 0 | 0.251 | 0.230 |
| K-Means | PCA (2 components) | k=2 | 201 / 219 | 0 | 0.414 | 0.219 |
| Hierarchical | Original | `complete` linkage, k=2 | 182 / 238 | 0 | 0.210 | 0.210 |
| Hierarchical | PCA (7 components) | `ward` linkage, k=2 | 228 / 192 | 0 | 0.206 | 0.188 |
| DBSCAN | Original | `eps`=2.07, `min_samples`=5 | 36 / 305 | 79 | 0.307 | 0.307 (without noise) |
| DBSCAN | PCA (7 / 2 components) | No valid result | — | — | — | — |

**PCA:** PC1 alone keeps **39.7%** of the variance and represents overall **activity and spend**; 7 components keep 91%.

## Best Model

**Hierarchical Clustering, `average` linkage, k = 2, on the 2 PCA components.**

- Selected because it has the **highest Silhouette on the original features (0.291)** among the results that assign every customer to a cluster.
- DBSCAN is not a candidate: 79 customers (19%) are noise and belong to no segment, and its Silhouette is calculated only on the clustered customers.
- The Silhouette is still low (below 0.3): the clusters overlap, and the customers form a continuum rather than clearly separated groups.

| | Cluster 0 — Lapsing customers | Cluster 1 — Active customers |
|---|---|---|
| Size | 72 (17%) | 348 (83%) |
| Last order | 39 days ago | 10 days ago |
| September spend | 26 SAR | 400 SAR |
| Spend trend | −104 SAR | +16 SAR |
| Orders (Jun–Sep) | 4.3 | 10.0 |
| October high spenders (not used in clustering) | 32% | 52% |

## Anomaly Detection

Isolation Forest flags **21 customers** (5%) of two types:
- **3 extreme high spenders** (5,677–12,266 SAR in four months).
- **18 very low-activity customers**, many with unusual return or cancellation rates.

15 of the 21 anomalies belong to the lapsing cluster.

## Conclusion

1. **A group of lapsing customers exists:** 72 customers who almost stopped buying in September. Hierarchical Clustering and DBSCAN found this group independently (34 of DBSCAN's 36-customer cluster are in it).
2. **Recency matters, not only total spend:** the split appears in recent behavior (`recency_days`, `spend_last_30d`, `spend_trend`), not in `frequency` vs. `monetary` alone.
3. **The customers form a continuum:** low Silhouette scores, a smooth Elbow curve, and the k-distance plot all show no clearly separated groups, which is consistent with the limited accuracy of the supervised models.
4. **Activity is the main dimension:** PC1 (39.7%) is built from spend, frequency, and recency, matching the supervised finding that past spending is the strongest predictor.
5. **Demographics do not define the segments:** age, income, and city are almost the same in both clusters.
6. **Practical use:** the company can target lapsing customers with re-activation actions before they stop buying, and keep active customers engaged.

## Repository Structure

```
├── README.md
├── unsupervised.ipynb                     # full analysis
├── customer_profiles_challenge.csv        # raw customer data
└── customer_transactions_challenge.csv    # raw transaction data
```

## How to Run

Requirements: Python 3, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `scipy`, `kneed`.
Open `unsupervised.ipynb` (Jupyter or Google Colab) with the two CSV files in the same folder, then run all cells (the first cell installs `kneed`).
