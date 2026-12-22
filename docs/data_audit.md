# Data Audit Report (Part A)

## 1. Raw Dataset Overview (`data/raw/orders.csv`)

Audited via `audit_orders(read_orders())` on the unmodified generator output (`SEED = 2604`, Python 3.14.8, NumPy 2.5.5, pandas 3.1.2):

- **Shape**: `(4080, 21)` (4,080 rows, 21 columns)
- **Fully duplicated rows**: `80`
- **Unique `order_id` values**: `4,000`
- **Unique `customer_id` values**: `1,048`
- **Target (`refund_requested = 1`)**: `436 / 4,080` in raw (`427 / 4,000 = 10.675%` after deduplication)

### Schema, Data Types, and Missing Values

| Column | Dtype | Missing (Raw, N=4,080) | Missing (Post-Dedup, N=4,000) |
|---|---|---:|---:|
| `order_id` | `str` | 0 | 0 |
| `customer_id` | `str` | 0 | 0 |
| `order_date` | `str` | 0 | 0 |
| `order_hour` | `int64` | 0 | 0 |
| `city` | `str` | 0 | 0 |
| `city_tier` | `str` | 0 | 0 |
| `cuisine_category` | `str` | 0 | 0 |
| `membership_level` | `str` | 0 | 0 |
| `payment_mode` | `str` | 0 | 0 |
| `weather` | `str` | 0 | 0 |
| `items_count` | `int64` | 0 | 0 |
| `order_value_inr` | `int64` | 0 | 0 |
| `delivery_distance_km` | `float64` | 0 | 0 |
| `promised_eta_min` | `int64` | 0 | 0 |
| `actual_delivery_min` | `int64` | 0 | 0 |
| `restaurant_rating` | `float64` | 169 | 165 |
| `customer_age` | `float64` | 195 | 189 |
| `customer_tenure_days` | `int64` | 0 | 0 |
| `orders_last_90d` | `int64` | 0 | 0 |
| `avg_order_value_inr` | `int64` | 0 | 0 |
| `refund_requested` | `int64` | 0 | 0 |

### Numeric Summary (`df.describe()` on Raw Orders)

| Column | count | mean | std | min | 25% | 50% | 75% | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `order_hour` | 4080 | 17.2833 | 3.7804 | 10.0 | 14.00 | 18.0 | 20.0 | 23.0 |
| `items_count` | 4080 | 3.5892 | 1.5836 | 1.0 | 2.00 | 3.0 | 5.0 | 9.0 |
| `order_value_inr` | 4080 | 397.3439 | 370.3997 | 95.0 | 244.75 | 312.0 | 430.0 | 8874.0 |
| `delivery_distance_km` | 4080 | 4.1320 | 2.3687 | 0.4 | 2.40 | 3.7 | 5.4 | 14.0 |
| `promised_eta_min` | 4080 | 36.5123 | 9.9172 | 15.0 | 29.00 | 35.0 | 42.0 | 80.0 |
| `actual_delivery_min` | 4080 | 50.9583 | 18.8397 | 13.0 | 39.00 | 49.0 | 59.0 | 290.0 |
| `restaurant_rating` | 3911 | 4.0840 | 0.4919 | 2.5 | 3.70 | 4.1 | 4.4 | 5.0 |
| `customer_age` | 3885 | 40.7977 | 13.8887 | 18.0 | 28.00 | 41.0 | 53.0 | 65.0 |
| `customer_tenure_days` | 4080 | 557.5735 | 293.4215 | 3.0 | 417.75 | 588.0 | 755.0 | 1309.0 |
| `orders_last_90d` | 4080 | 10.9130 | 5.7751 | 1.0 | 5.00 | 13.0 | 15.0 | 22.0 |
| `avg_order_value_inr` | 4080 | 370.7203 | 184.1743 | 156.0 | 262.00 | 298.5 | 355.0 | 963.0 |
| `refund_requested` | 4080 | 0.1069 | 0.3090 | 0.0 | 0.00 | 0.0 | 0.0 | 1.0 |

## 2. Cleaning Decisions (`src/data.py -> clean_orders`)

1. **Duplicate removal**: `drop_duplicates(keep="first")` removes the `80` exact duplicate rows, leaving `4,000` unique orders (`4,000` unique `order_id`s).
2. **Date parsing**: `order_date` is parsed explicitly with `pd.to_datetime(..., format="%d-%m-%Y")` so day-first strings are never misread as month-first.
3. **Missing-value imputation**:
   - `restaurant_rating` (165 missing post-dedup) is imputed with the **median (`4.1`)**. Because ratings are bounded on `[2.5, 5.0]` and slightly left-skewed (`skew = -0.14`), the median preserves a realistic rating value on the observed 0.1-increment scale without sensitivity to extreme low ratings.
   - `customer_age` (189 missing post-dedup) is imputed with the **median (`41.0`)**. Age is bounded on `[18, 65]` and roughly uniform; the median keeps an integer-valued central estimate without introducing fractional distortion.
4. **High-value outlier flagging (`is_high_value_order`)**:
   - Computed via the 1.5 * IQR rule on the deduplicated `order_value_inr`: `Q1 = 245.00`, `Q3 = 429.00`, `IQR = 184.00`, `lower_fence = -31.00`, `upper_fence = 705.00`.
   - This flags **`410` orders** (`10.25%`) where `order_value_inr > 705.00`, including the 8 injected extreme orders (`4,500` to `8,874` INR).
   - **Why flagging is right and deleting would be wrong**: High-value orders reflect real heavy-tailed spend (including Silver-tier high-AOV customers around 750 INR) rather than impossible values; deleting ~10% of orders would discard legitimate high-revenue transactions and bias the refund-risk model away from high-value carts.
5. **Cleaned output**: `data/processed/orders_clean.csv` has shape `(4000, 22)`, `0` missing values, and `4,000` unique `order_id`s.

## 3. Feature Engineering Decisions (`src/features.py -> build_features`)

- **Date-time features**: `order_month` (1–6), `order_dayofweek` (0–6), `is_weekend` (`1` for Saturday/Sunday else `0`).
- **Derived numeric features**:
  - `delay_min = actual_delivery_min - promised_eta_min`
  - `delay_ratio = delay_min / promised_eta_min`
  - `value_per_item = order_value_inr / items_count`
- **Distance bands (`distance_band`)**: Manually chosen bin edges `[0.0, 3.0, 6.0, 9.0, inf]` with labels `["short", "medium", "long", "very_long"]` (`include_lowest=True, right=True`). Every observed value (`0.4` to `14.0` km) and any positive new order lands in a band with zero missing values (`short: 1,525`, `medium: 1,725`, `long: 591`, `very_long: 159`).
- **Ordinal encoding (`membership_level_code`)**: Mapped explicitly as `{"Basic": 0, "Silver": 1, "Gold": 2}`. Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it places `Gold` between `Basic` and `Silver`, violating the true monotonic loyalty hierarchy (`Basic < Silver < Gold`). That false ordering would mislead linear and distance-based models into treating `Gold` as an intermediate tier rather than the highest tier.
- **One-hot columns**: Fixed deterministic indicator columns for `city_tier` (2), `cuisine_category` (6), `payment_mode` (4), and `weather` (2).
- **Deferred scaling and known simplification**: Numeric feature scaling is performed inside `src/train.py` (Part B) rather than in `build_features` so that scaling parameters (mean and standard deviation) are fitted strictly on the 80% training split and never leak test-set distribution information into training. As a known simplification by design, the cleaning imputation medians in Part A and customer segmentation in Part B are computed across all rows.
