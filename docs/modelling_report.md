# Modelling Report (Part B)

All metrics below are generated directly from `src/segments.py` and `src/train.py` on `data/processed/orders_features.csv` (`SEED = 2604`, `random_state = 42`).

## 1. Customer Segmentation (`src/segments.py`)

A customer-level table (`1,048` unique customers) was built using `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`, standardized with `StandardScaler`, and clustered with K-Means (`random_state=42`, `n_init=10`) for `K = 2..6`:

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 1473.63 | 0.5337 |
| **3** | **465.91** | **0.7000** |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

**Choice of K (`K = 3`)**: Inertia drops steeply by 68.4% from `K=2` (`1473.63`) to `K=3` (`465.91`) and flattens for `K >= 4`, forming a clear elbow at `K = 3`. Simultaneously, the silhouette score reaches a distinct maximum of `0.7000` at `K = 3` before falling to `0.5825` at `K = 4`, indicating three well-separated customer cohorts.

### Segment Profiles (`K = 3`)

| Segment ID | Business Name | Customers | Mean Orders (90d) | Mean AOV (INR) | Mean Tenure (days) | Orders | Order Refund Rate |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | New Low-Frequency | 366 | 2.22 | 325.95 | 60.99 | 675 | 11.41% |
| 1 | Frequent Loyalists | 412 | 14.00 | 278.58 | 704.57 | 2,605 | 9.90% |
| 2 | High-Value Occasional | 270 | 5.12 | 740.00 | 510.99 | 720 | 12.78% |

## 2. Stratified Train/Test Split (`src/train.py`)

`data/processed/orders_model.csv` (`4,000` rows, `40` numeric/one-hot features after encoding `distance_band` and `segment`) was split 80/20 with `stratify=refund_requested` and `random_state=42`:

| Split | Total Rows | `refund_requested = 0` | `refund_requested = 1` | Positive Rate |
|---|---:|---:|---:|---:|
| Train (80%) | 3,200 | 2,858 | 342 | 10.69% |
| Test (20%) | 800 | 715 | 85 | 10.63% |

## 3. Dummy Baseline and Logistic Regression

- **Always-"no refund" baseline test accuracy**: `0.8938` (`89.38%`).
- **Why accuracy is a poor measure here**: Because 89.38% of orders do not request a refund, a trivial classifier that never flags any risky order achieves 89.38% accuracy while catching 0% of actual refunds (`recall = 0.00`). Care operations need to rank and catch the minority refund cases, so ROC AUC, recall, precision, and F1 are far more informative than raw accuracy.

### Logistic Regression Test Confusion Matrix (Threshold = 0.5)

| Actual \ Predicted | Predicted 0 (No Refund) | Predicted 1 (Refund) |
|---|---:|---:|
| **Actual 0 (No Refund)** | 713 (TN) | 2 (FP) |
| **Actual 1 (Refund)** | 67 (FN) | 18 (TP) |

Test metrics: Precision = `0.9000`, Recall = `0.2118`, F1 = `0.3429`, ROC AUC = `0.7924`.

## 4. Untuned Model Comparison and Overfitting Check

| Model | Test Precision | Test Recall | Test F1 | Test ROC AUC | Train ROC AUC | 5-Fold CV ROC AUC (Mean ± Std) | Overfit Gap (Train − CV) | Overfitting Assessment |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.9000 | 0.2118 | 0.3429 | 0.7924 | 0.7921 | 0.7660 ± 0.0262 | +0.0261 | Minimal gap (+0.0261); generalizes cleanly without overfitting. |
| Random Forest (untuned) | 0.8889 | 0.1882 | 0.3107 | 0.7401 | 1.0000 | 0.7406 ± 0.0187 | +0.2594 | Clear overfitting (+0.2594); unpruned trees memorize training data. |
| XGBoost (untuned) | 0.6923 | 0.2118 | 0.3243 | 0.7077 | 1.0000 | 0.7071 ± 0.0215 | +0.2929 | Severe overfitting (+0.2929); deep default trees overfit noisy minority labels. |

The best untuned baseline by 5-fold CV ROC AUC is **Logistic Regression** (`0.7660`), saved as `models/model_v1.pkl`.

## 5. Hyperparameter Tuning (5-Fold Stratified CV, `scoring="roc_auc"`)

- **Chosen CV metric**: `roc_auc` — because refund requests are imbalanced (10.68% positive) and the operational decision threshold is selected separately via a cost matrix, `roc_auc` evaluates probability ranking quality across all thresholds without committing prematurely to 0.5.
- **Random Forest (`GridSearchCV`)**: evaluated **27** combinations (`n_estimators`: `[100, 200, 300]`, `max_depth`: `[4, 6, 8]`, `min_samples_leaf`: `[2, 5, 10]`).
- **XGBoost (`RandomizedSearchCV`)**: evaluated **20** combinations (`n_iter=20`, `random_state=42`).

| Tuned Model | Combinations | Best Parameters | 5-Fold CV ROC AUC | Test Precision | Test Recall | Test F1 | Test ROC AUC |
|---|---:|---|---:|---:|---:|---:|---:|
| Tuned Random Forest | 27 | `max_depth=6`, `min_samples_leaf=10`, `n_estimators=300` | 0.7634 | 1.0000 | 0.1765 | 0.3000 | 0.7800 |
| **Tuned XGBoost** | 20 | `n_estimators=150`, `max_depth=2`, `learning_rate=0.02`, `min_child_weight=5`, `subsample=1.0`, `colsample_bytree=1.0` | **0.7750** | 1.0000 | 0.1882 | 0.3168 | 0.7950 |

**Champion selection**: **Tuned XGBoost** is selected as the champion (`models/model_v2.pkl`) strictly because it achieved the higher 5-fold CV ROC AUC (`0.7750` vs `0.7634`), not by inspecting test metrics.

## 6. Cost-Based Decision Threshold (`RISK_THRESHOLD`)

Cost model: `FP = INR 15` (unnecessary proactive check), `FN = INR 120` (missed refund). Evaluated on the champion's test-set probabilities:

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.2** | 658 | 57 | 46 | 39 | 0.4063 | 0.4588 | 0.4309 | **6,375** |
| 0.3 | 703 | 12 | 62 | 23 | 0.6571 | 0.2706 | 0.3833 | 7,620 |
| 0.4 | 714 | 1 | 66 | 19 | 0.9500 | 0.2235 | 0.3619 | 7,935 |
| 0.5 | 715 | 0 | 69 | 16 | 1.0000 | 0.1882 | 0.3168 | 8,280 |

The cheapest threshold is **`0.2`** (INR 6,375), recorded as `RISK_THRESHOLD = 0.2` in `src/predict.py`. *Limitation*: This threshold was selected directly on the test-set probability distribution rather than a separate validation split, so the reported INR 6,375 cost may be slightly optimistic on unseen future orders.

## 7. Regularization and Feature Interpretation

### L2 vs L1 Logistic Regression (`solver="liblinear"`, `C=1.0`)

- **L2 regularization**: `0` zero coefficients (all 40 features retained with shrunk weights).
- **L1 regularization**: `9` coefficients set to exactly zero (`promised_eta_min`, `actual_delivery_min`, `value_per_item`, `cuisine_category_North Indian`, `payment_mode_Wallet`, `distance_band_medium`, `distance_band_long`, `segment_1`, `segment_2`), automatically pruning collinear delivery-time columns and weak indicators.

### Random Forest OOB Score and Top-10 Feature Importance

- **Untuned Random Forest OOB Score**: `0.9034`

| Rank | Feature | Impurity Importance | Test Permutation ROC AUC (Mean ± Std) | Real Signal? |
|---:|---|---:|---:|---|
| 1 | `delay_ratio` | 0.1122 | +0.0324 ± 0.0153 | Yes (strongest driver) |
| 2 | `delay_min` | 0.1016 | +0.0240 ± 0.0164 | Yes (strong driver) |
| 3 | `actual_delivery_min` | 0.0878 | +0.0147 ± 0.0076 | Yes |
| 4 | `avg_order_value_inr` | 0.0558 | -0.0050 ± 0.0060 | No real signal (impurity noise) |
| 5 | `value_per_item` | 0.0542 | -0.0027 ± 0.0082 | No real signal (impurity noise) |
| 6 | `restaurant_rating` | 0.0538 | +0.0252 ± 0.0086 | Yes (strong driver) |
| 7 | `order_value_inr` | 0.0538 | -0.0006 ± 0.0057 | No real signal (impurity noise) |
| 8 | `customer_tenure_days` | 0.0508 | +0.0037 ± 0.0044 | Weak positive signal |
| 9 | `delivery_distance_km` | 0.0498 | -0.0032 ± 0.0088 | No real signal (impurity noise) |
| 10 | `promised_eta_min` | 0.0448 | -0.0035 ± 0.0082 | No real signal (impurity noise) |

The top true drivers (`delay_ratio`, `delay_min`, `actual_delivery_min`, `restaurant_rating`, and `customer_tenure_days`) make clear business sense because late deliveries and poorly rated restaurants trigger customer dissatisfaction and refunds, while longer-tenured customers churn/refund slightly less often. Conversely, continuous monetary/distance columns (`avg_order_value_inr`, `value_per_item`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`) show high impurity importance solely from continuous split cardinality, with zero or negative test permutation ROC AUC.

## 8. Fairness Check (`city_tier` at `RISK_THRESHOLD = 0.2`)

| Group | Test Sample Size (n) | Positives | Predicted Risky Rate (Demographic Parity) | Recall (TPR) | Precision (PPV) |
|---|---:|---:|---:|---:|---:|
| Metro | 634 | 67 | 10.41% (0.1041) | 44.78% (0.4478) | 45.45% (0.4545) |
| Tier-2 | 166 | 18 | 18.07% (0.1807) | 50.00% (0.5000) | 30.00% (0.3000) |
| **Absolute Gap** | — | — | **7.66 pp (0.0766)** | **5.22 pp (0.0522)** | **15.45 pp (0.1545)** |

*(Indicative only: Tier-2 contains only 18 positive test orders, so a few predictions swing rates noticeably.)*

- **Assessment**: The recall gap (`5.22 pp`) is small and acceptable given the 18-positive sample size, while the predicted-risky gap (`7.66 pp`) and precision gap (`15.45 pp`) reflect genuinely higher delay rates in Tier-2 (+7 min delay penalty in operations, 13.10% vs 10.05% base refund rate) rather than arbitrary model bias. However, a 15.45 pp precision gap means Tier-2 orders receive slightly more false-positive proactive checks.
- **Concrete mitigation**: Apply group-calibrated probability thresholds (or post-processing threshold adjustment by `city_tier`, e.g., slightly higher threshold for Tier-2) or reweight training samples / include `city_tier`-specific delay calibration if precision parity is strictly required.
