"""Part B: Train, cross-validate, tune, evaluate, and version refund-risk models."""
from __future__ import annotations

import os
from datetime import date
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import prepare_model_features

RANDOM_STATE = 42
COST_FP = 15
COST_FN = 120


def eval_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Compute precision, recall, F1, ROC AUC, and confusion matrix counts."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost": int(COST_FP * fp + COST_FN * fn),
    }


def run_training(
    model_csv_path: str = os.path.join("data", "processed", "orders_model.csv"),
) -> Dict[str, Any]:
    """Train baselines, tune ensembles, run cost/regularization/fairness checks, and save models."""
    df = pd.read_csv(model_csv_path)
    X = prepare_model_features(df)
    y = df["refund_requested"].astype(int).to_numpy()
    city_tier = df["city_tier"].to_numpy()

    X_train, X_test, y_train, y_test, tier_train, tier_test = train_test_split(
        X, y, city_tier, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Always-no-refund dummy baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_acc = float(accuracy_score(y_test, dummy.predict(X_test)))

    # 2. Untuned baselines: LogisticRegression, RandomForest (oob_score=True), XGBoost
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    rf_base = RandomForestClassifier(
        n_estimators=200, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1
    )
    xgb_base = XGBClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=1,
    )

    baselines = {
        "LogisticRegression": lr_pipe,
        "RandomForest": rf_base,
        "XGBoost": xgb_base,
    }

    baseline_rows: List[Dict[str, Any]] = []
    fitted_baselines: Dict[str, Any] = {}
    for name, est in baselines.items():
        cv_scores = cross_val_score(est, X_train, y_train, cv=cv, scoring="roc_auc")
        est.fit(X_train, y_train)
        fitted_baselines[name] = est

        train_prob = est.predict_proba(X_train)[:, 1]
        test_prob = est.predict_proba(X_test)[:, 1]
        train_auc = float(roc_auc_score(y_train, train_prob))
        test_m = eval_binary_metrics(y_test, test_prob, threshold=0.5)

        baseline_rows.append(
            {
                "model": name,
                "train_roc_auc": train_auc,
                "cv_roc_auc_mean": float(cv_scores.mean()),
                "cv_roc_auc_std": float(cv_scores.std()),
                "overfit_gap": float(train_auc - cv_scores.mean()),
                **test_m,
            }
        )

    best_v1_row = max(baseline_rows, key=lambda r: r["cv_roc_auc_mean"])
    model_v1 = fitted_baselines[best_v1_row["model"]]

    # 3. Hyperparameter tuning
    rf_param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8],
        "min_samples_leaf": [2, 5, 10],
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(oob_score=True, random_state=RANDOM_STATE, n_jobs=-1),
        param_grid=rf_param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)

    xgb_param_dist = {
        "n_estimators": [100, 150, 200, 300],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.02, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    xgb_rand = RandomizedSearchCV(
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1),
        param_distributions=xgb_param_dist,
        n_iter=20,
        cv=cv,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_rand.fit(X_train, y_train)

    tuned_candidates = [
        ("Tuned RandomForest", rf_grid, len(rf_grid.cv_results_["params"])),
        ("Tuned XGBoost", xgb_rand, len(xgb_rand.cv_results_["params"])),
    ]
    tuned_rows = []
    for name, search, n_combos in tuned_candidates:
        best_est = search.best_estimator_
        test_prob = best_est.predict_proba(X_test)[:, 1]
        test_m = eval_binary_metrics(y_test, test_prob, threshold=0.5)
        tuned_rows.append(
            {
                "model": name,
                "n_combos": int(n_combos),
                "best_params": search.best_params_,
                "cv_roc_auc": float(search.best_score_),
                **test_m,
            }
        )

    champion_row = max(tuned_rows, key=lambda r: r["cv_roc_auc"])
    champion_name = champion_row["model"]
    champion_model = rf_grid.best_estimator_ if "RandomForest" in champion_name else xgb_rand.best_estimator_

    # 4. Threshold cost analysis on test set for champion
    champ_test_prob = champion_model.predict_proba(X_test)[:, 1]
    threshold_rows = []
    for thr in [0.2, 0.3, 0.4, 0.5]:
        m = eval_binary_metrics(y_test, champ_test_prob, threshold=thr)
        threshold_rows.append({"threshold": thr, **m})
    best_thr_row = min(threshold_rows, key=lambda r: r["cost"])
    chosen_threshold = float(best_thr_row["threshold"])

    # 5. L1 vs L2 Logistic Regression comparison (using saga/liblinear)
    scaler_reg = StandardScaler()
    X_train_sc = scaler_reg.fit_transform(X_train)
    lr_l2 = LogisticRegression(
        l1_ratio=0.0, C=1.0, solver="liblinear", max_iter=2000, random_state=RANDOM_STATE
    )
    lr_l1 = LogisticRegression(
        l1_ratio=1.0, C=1.0, solver="liblinear", max_iter=2000, random_state=RANDOM_STATE
    )
    lr_l2.fit(X_train_sc, y_train)
    lr_l1.fit(X_train_sc, y_train)

    l2_zeros = int(np.sum(lr_l2.coef_[0] == 0.0))
    l1_zero_mask = lr_l1.coef_[0] == 0.0
    l1_zeros = int(np.sum(l1_zero_mask))
    l1_removed_features = [col for col, is_z in zip(X.columns, l1_zero_mask) if is_z]

    # 6. Random Forest OOB score, top-10 impurity importance, and test permutation importance
    rf_oob = float(rf_base.oob_score_)
    imp_df = pd.DataFrame(
        {"feature": X.columns, "impurity_importance": rf_base.feature_importances_}
    ).sort_values("impurity_importance", ascending=False)
    top10_df = imp_df.head(10).copy().reset_index(drop=True)

    perm = permutation_importance(
        rf_base, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
    )
    perm_map_mean = dict(zip(X.columns, perm.importances_mean))
    perm_map_std = dict(zip(X.columns, perm.importances_std))
    top10_df["perm_auc_mean"] = top10_df["feature"].map(perm_map_mean)
    top10_df["perm_auc_std"] = top10_df["feature"].map(perm_map_std)

    # 7. Fairness check across city_tier (Metro vs Tier-2) at chosen_threshold
    champ_pred = (champ_test_prob >= chosen_threshold).astype(int)
    fairness_rows = []
    for grp in ["Metro", "Tier-2"]:
        mask = tier_test == grp
        y_g = y_test[mask]
        p_g = champ_pred[mask]
        fairness_rows.append(
            {
                "group": grp,
                "n": int(mask.sum()),
                "positives": int(y_g.sum()),
                "predicted_risky_rate": float(p_g.mean()),
                "recall": float(recall_score(y_g, p_g, zero_division=0)),
                "precision": float(precision_score(y_g, p_g, zero_division=0)),
            }
        )

    # 8. Save models/model_v1.pkl and models/model_v2.pkl
    os.makedirs("models", exist_ok=True)
    joblib.dump(model_v1, os.path.join("models", "model_v1.pkl"))
    joblib.dump(champion_model, os.path.join("models", "model_v2.pkl"))

    return {
        "feature_columns": list(X.columns),
        "train_shape": X_train.shape,
        "test_shape": X_test.shape,
        "train_counts": {0: int((y_train == 0).sum()), 1: int((y_train == 1).sum())},
        "test_counts": {0: int((y_test == 0).sum()), 1: int((y_test == 1).sum())},
        "dummy_acc": dummy_acc,
        "baseline_rows": baseline_rows,
        "best_v1_row": best_v1_row,
        "tuned_rows": tuned_rows,
        "champion_row": champion_row,
        "threshold_rows": threshold_rows,
        "chosen_threshold": chosen_threshold,
        "l2_zeros": l2_zeros,
        "l1_zeros": l1_zeros,
        "l1_removed_features": l1_removed_features,
        "rf_oob": rf_oob,
        "top10_importance": top10_df,
        "fairness_rows": fairness_rows,
        "date": str(date.today()),
    }


if __name__ == "__main__":
    res = run_training()
    print("Split:", res["train_shape"], res["test_shape"])
    print("Train counts:", res["train_counts"], "Test counts:", res["test_counts"])
    print(f"Dummy always-0 test accuracy: {res['dummy_acc']:.4f}")
    print("\nBaselines:")
    print(pd.DataFrame(res["baseline_rows"]).to_string(index=False))
    print("\nTuned models:")
    print(pd.DataFrame(res["tuned_rows"]).to_string(index=False))
    print("\nChampion:", res["champion_row"]["model"], "Chosen threshold:", res["chosen_threshold"])
    print("\nThreshold cost table:")
    print(pd.DataFrame(res["threshold_rows"]).to_string(index=False))
    print(f"\nL2 zero coeffs: {res['l2_zeros']} | L1 zero coeffs: {res['l1_zeros']}")
    print("L1 removed:", res["l1_removed_features"])
    print(f"\nRF OOB score: {res['rf_oob']:.4f}")
    print("\nTop 10 RF features + Test Permutation Importance (ROC AUC):")
    print(res["top10_importance"].to_string(index=False))
    print("\nFairness (Metro vs Tier-2):")
    print(pd.DataFrame(res["fairness_rows"]).to_string(index=False))
