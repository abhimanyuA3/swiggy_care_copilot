# Model Registry

| Version | File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (at 0.5 / at 0.2) | Date |
|---|---|---|---|---|---:|---:|---|
| `v1` | `models/model_v1.pkl` | `data/processed/orders_model.csv` (80% train split, N=3,200) | `Pipeline(StandardScaler, LogisticRegression)` (best untuned baseline) | `max_iter=2000`, `C=1.0`, `l2` penalty, `random_state=42` | 0.7924 | 0.3429 (at 0.5) | 2026-12-17 |
| `v2` | `models/model_v2.pkl` | `data/processed/orders_model.csv` (80% train split, N=3,200) | `XGBClassifier` (champion via 5-fold CV ROC AUC) | `n_estimators=150`, `max_depth=2`, `learning_rate=0.02`, `min_child_weight=5`, `subsample=1.0`, `colsample_bytree=1.0`, `random_state=42` | 0.7950 | 0.3168 (at 0.5) / 0.4309 (at `RISK_THRESHOLD=0.2`) | 2026-12-17 |
