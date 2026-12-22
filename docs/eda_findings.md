# Exploratory Data Analysis Findings (Part A)

All metrics below are computed directly from `data/raw/orders.csv` (`N = 4,080`, `SEED = 2604`) via `src/data.py`, alongside deduplicated `orders_clean.csv` (`N = 4,000`) notes where cleaning affects counts.

## (a) Five-Number Summary and Skewness

Computed on raw `orders.csv` (`N = 4,080`, dropping NaN for `restaurant_rating` where `N = 3,911`):

| Feature | Min | Q1 | Median | Q3 | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|
| `order_value_inr` | 95.00 | 244.75 | 312.00 | 430.00 | 8874.00 | 12.3420 |
| `delivery_distance_km` | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 | 1.0593 |
| `actual_delivery_min` | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 | 2.6294 |
| `restaurant_rating` | 2.50 | 3.70 | 4.10 | 4.40 | 5.00 | -0.1385 |

*(On deduplicated `orders_clean.csv`, `N = 4,000`: `order_value_inr` Q1=245.00, median=311.00, Q3=429.00, skew=12.5939; `actual_delivery_min` skew=2.5992; `delivery_distance_km` skew=1.0649; `restaurant_rating` Q1=3.80, skew=-0.1438.)*

**Most skewed feature**: `order_value_inr` (`skewness = 12.34` raw, `12.59` clean) is the most skewed because log-normal order variation combined with high-AOV Silver customers and 8 injected extreme values (4,500–8,874 INR) creates a long upper tail far above Q3 (`430.00` INR).

## (b) Outlier Counts by the 1.5 x IQR Rule

Using `lower_fence = Q1 - 1.5 * IQR` and `upper_fence = Q3 + 1.5 * IQR`:

| Feature | Lower Fence | Upper Fence | Outliers (Raw, N=4,080) | Outliers (Clean, N=4,000) |
|---|---:|---:|---:|---:|
| `order_value_inr` | -33.12 (raw) / -31.00 (clean) | 707.88 (raw) / 705.00 (clean) | 421 | 410 |
| `delivery_distance_km` | -2.10 | 9.90 | 106 | 105 |
| `actual_delivery_min` | 9.00 | 89.00 | 108 | 105 |
| `restaurant_rating` | 2.65 (raw) / 2.90 (clean) | 5.45 (raw) / 5.30 (clean) | 13 | 23 |

## (c) Pearson Correlation with `refund_requested` (Sorted by Absolute Value)

| Rank | Feature | Corr (Raw, N=4,080) | Corr (Clean, N=4,000) |
|---:|---|---:|---:|
| 1 | `actual_delivery_min` | +0.3343 | +0.3323 |
| 2 | `restaurant_rating` | -0.1204 | -0.1200 |
| 3 | `order_hour` | +0.0769 | +0.0784 |
| 4 | `items_count` | +0.0512 | +0.0503 |
| 5 | `orders_last_90d` | -0.0337 | -0.0364 |
| 6 | `avg_order_value_inr` | +0.0334 | +0.0366 |
| 7 | `delivery_distance_km` | +0.0197 | +0.0161 |
| 8 | `promised_eta_min` | +0.0170 | +0.0143 |
| 9 | `customer_tenure_days` | -0.0154 | -0.0175 |
| 10 | `customer_age` | -0.0062 | -0.0072 |
| 11 | `order_value_inr` | +0.0004 | +0.0032 |

`actual_delivery_min` has by far the strongest linear relationship with refund requests (`+0.33`), followed by `restaurant_rating` (`-0.12`) and evening peak `order_hour` (`+0.08`).

## (d) Refund Rate by Group (`refund_requested = 1` Percentage)

### By `city_tier`
| City Tier | Orders (Raw) | Refunds (Raw) | Refund Rate (Raw) | Orders (Clean) | Refunds (Clean) | Refund Rate (Clean) |
|---|---:|---:|---:|---:|---:|---:|
| Metro | 3,242 | 326 | 10.06% | 3,183 | 320 | 10.05% |
| Tier-2 | 838 | 110 | 13.13% | 817 | 107 | 13.10% |

### By `payment_mode`
| Payment Mode | Orders (Raw) | Refunds (Raw) | Refund Rate (Raw) | Orders (Clean) | Refunds (Clean) | Refund Rate (Clean) |
|---|---:|---:|---:|---:|---:|---:|
| Cash on Delivery | 696 | 84 | 12.07% | 694 | 84 | 12.10% |
| Wallet | 418 | 48 | 11.48% | 406 | 46 | 11.33% |
| Card | 758 | 83 | 10.95% | 743 | 80 | 10.77% |
| UPI | 2,208 | 221 | 10.01% | 2,157 | 217 | 10.06% |

### By `weather`
| Weather | Orders (Raw) | Refunds (Raw) | Refund Rate (Raw) | Orders (Clean) | Refunds (Clean) | Refund Rate (Clean) |
|---|---:|---:|---:|---:|---:|---:|
| Clear | 3,299 | 323 | 9.79% | 3,230 | 314 | 9.72% |
| Rain | 781 | 113 | 14.47% | 770 | 113 | 14.68% |

Tier-2 cities (+3.05 pp over Metro) and Rain conditions (+4.95 pp over Clear on clean orders) exhibit notably higher refund rates, consistent with the additional delivery delays during peak/rain/Tier-2 operations.
