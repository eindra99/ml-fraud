"""Project 1: fraud detection, end to end.

Steps:
  1. Load data + quick EDA
  2. Stratified train/test split (test set is locked away until the end)
  3. Preprocessing pipeline (impute, scale, one-hot encode, feature engineering)
  4. Compare a dummy baseline + 4 models with 5-fold cross-validation (train set only)
  5. Tune the best model's hyperparameters (train set only)
  6. Tune the decision threshold on out-of-fold predictions (train set only)
  7. Final evaluation on the untouched test set
  8. Explainability (permutation importance) + plots
  9. Save the full pipeline with Joblib
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.common.config import COST_FN, COST_FP, DATA_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR

TARGET = "is_fraud"
NUMERIC = ["log_amount", "hour", "distance_from_home_km", "txn_count_24h",
           "customer_age", "account_age_days"]
BINARY = ["is_foreign", "card_present", "is_night"]
CATEGORICAL = ["merchant_category"]


# ---------------------------------------------------------------- helpers
def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-by-row feature engineering. Lives INSIDE the pipeline, so the API
    applies exactly the same logic at prediction time (no training-serving skew)."""
    df = df.copy()
    df["log_amount"] = np.log1p(df["amount"])      # tames the long tail / outliers
    df["is_night"] = df["hour"].between(0, 5).astype(int)
    return df


def build_preprocessor() -> Pipeline:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),   # median is robust to outliers
        ("scale", StandardScaler()),                     # needed by Logistic Regression
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),  # unseen category at serving -> all zeros
    ])
    columns = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("bin", "passthrough", BINARY),
        ("cat", categorical_pipe, CATEGORICAL),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("columns", columns),
    ])


def make_pipeline(model) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def get_models(pos_weight: float) -> dict:
    return {
        "Dummy (predicts base rate)": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20, class_weight="balanced",
            random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr",
            n_jobs=-1, random_state=RANDOM_STATE),
    }


SEARCH_SPACES = {
    "Logistic Regression": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "Decision Tree": {"model__max_depth": [3, 4, 5, 6, 8, 10],
                      "model__min_samples_leaf": [5, 10, 20, 50, 100]},
    "Random Forest": {"model__max_depth": [None, 6, 10, 15],
                      "model__min_samples_leaf": [1, 3, 5, 10],
                      "model__max_features": ["sqrt", 0.5]},
    "XGBoost": {"model__max_depth": [2, 3, 4, 5, 6],
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__n_estimators": [200, 400, 600],
                "model__min_child_weight": [1, 3, 5]},
}


def total_cost(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fn * COST_FN + fp * COST_FP


def best_threshold(y_true, proba) -> tuple[float, float]:
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = [total_cost(y_true, (proba >= t).astype(int)) for t in thresholds]
    i = int(np.argmin(costs))
    return float(thresholds[i]), float(costs[i])


def threshold_report(y_true, proba, threshold: float) -> dict:
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"threshold": round(threshold, 2), "TP": int(tp), "FP": int(fp),
            "FN": int(fn), "TN": int(tn),
            "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
            "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
            "total_cost": float(fn * COST_FN + fp * COST_FP)}


# ---------------------------------------------------------------- main
def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load + quick EDA ------------------------------------------------
    section("1. DATA OVERVIEW")
    df = pd.read_csv(DATA_DIR / "fraud_synthetic.csv")
    print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    print(f"Fraud rate: {df[TARGET].mean():.2%}  ({df[TARGET].sum()} fraud cases)")
    print("\nMissing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())
    print("\nAmount summary (note the huge max = outliers):")
    print(df["amount"].describe().round(2).to_string())
    print("\nFraud rate by merchant category:")
    print(df.groupby("merchant_category")[TARGET].mean().sort_values(ascending=False)
          .map("{:.2%}".format).to_string())

    # 2. Split -------------------------------------------------------------
    section("2. STRATIFIED TRAIN/TEST SPLIT")
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train):,} rows, fraud rate {y_train.mean():.2%}")
    print(f"Test:  {len(X_test):,} rows, fraud rate {y_test.mean():.2%}")
    print("The test set is now locked away until step 7.")

    # 3+4. Cross-validated model comparison (train set only) ---------------
    section("3. MODEL COMPARISON (5-fold stratified CV on train set)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    models = get_models(pos_weight)
    rows = []
    for name, model in models.items():
        res = cross_validate(make_pipeline(model), X_train, y_train, cv=cv,
                             scoring=["average_precision", "roc_auc"], n_jobs=-1)
        rows.append({"model": name,
                     "PR-AUC mean": res["test_average_precision"].mean(),
                     "PR-AUC std": res["test_average_precision"].std(),
                     "ROC-AUC mean": res["test_roc_auc"].mean()})
        print(f"  done: {name}")
    cv_table = pd.DataFrame(rows).sort_values("PR-AUC mean", ascending=False)
    print("\n" + cv_table.round(4).to_string(index=False))

    best_name = cv_table[~cv_table["model"].str.startswith("Dummy")].iloc[0]["model"]
    print(f"\nBest by CV PR-AUC: {best_name}")

    # 5. Hyperparameter tuning (train set only) -----------------------------
    section(f"4. HYPERPARAMETER TUNING: {best_name}")
    space = SEARCH_SPACES[best_name]
    n_combos = int(np.prod([len(v) for v in space.values()]))
    search = RandomizedSearchCV(
        make_pipeline(models[best_name]), space,
        n_iter=min(15, n_combos), scoring="average_precision", cv=cv,
        random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    before = cv_table.loc[cv_table["model"] == best_name, "PR-AUC mean"].iloc[0]
    print(f"CV PR-AUC before tuning: {before:.4f}")
    print(f"CV PR-AUC after tuning:  {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")
    final_pipe = search.best_estimator_

    # 6. Threshold tuning on out-of-fold predictions (train set only) ------
    section("5. THRESHOLD TUNING (out-of-fold predictions, train set only)")
    oof_proba = cross_val_predict(final_pipe, X_train, y_train, cv=cv,
                                  method="predict_proba", n_jobs=-1)[:, 1]
    thr, _ = best_threshold(y_train, oof_proba)
    print(f"Cost-minimising threshold: {thr:.2f}  (costs: FN=${COST_FN:.0f}, FP=${COST_FP:.0f})")
    print(f"Textbook threshold C_FP/(C_FP+C_FN) = {COST_FP / (COST_FP + COST_FN):.3f}, "
          "but that only holds for calibrated probabilities.\n"
          "Class weighting inflates predicted probabilities, so the best threshold is higher.")

    # 7. Final test evaluation ---------------------------------------------
    section("6. FINAL EVALUATION ON THE UNTOUCHED TEST SET")
    final_pipe.fit(X_train, y_train)
    test_proba = final_pipe.predict_proba(X_test)[:, 1]
    print(f"Test PR-AUC:  {average_precision_score(y_test, test_proba):.4f}  "
          f"(dummy baseline = fraud rate = {y_test.mean():.4f})")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, test_proba):.4f}")
    at_default = threshold_report(y_test, test_proba, 0.5)
    at_tuned = threshold_report(y_test, test_proba, thr)
    print("\n" + pd.DataFrame([at_default, at_tuned],
                              index=["default 0.5", "tuned"]).to_string())

    # 8. Explainability + plots --------------------------------------------
    section("7. FEATURE IMPORTANCE (permutation, on test set)")
    perm = permutation_importance(final_pipe, X_test, y_test, scoring="average_precision",
                                  n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    importance = (pd.Series(perm.importances_mean, index=X_test.columns)
                  .sort_values(ascending=False))
    print("Drop in PR-AUC when each column is shuffled (bigger = more important):")
    print(importance.round(4).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, model in models.items():
        if name.startswith("Dummy"):
            continue
        pipe = final_pipe if name == best_name else make_pipeline(model).fit(X_train, y_train)
        PrecisionRecallDisplay.from_estimator(pipe, X_test, y_test, ax=axes[0], name=name)
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=axes[1], name=name)
    axes[0].set_title("Precision-Recall curves (test)")
    axes[1].set_title("ROC curves (test)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "fraud_curves.png", dpi=120)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (test_proba >= thr).astype(int), display_labels=["legit", "fraud"], ax=ax)
    ax.set_title(f"Confusion matrix (threshold {thr:.2f})")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "fraud_confusion_matrix.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    importance.iloc[::-1].plot.barh(ax=ax)
    ax.set_title("Permutation importance (drop in PR-AUC)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "fraud_feature_importance.png", dpi=120)
    print(f"\nPlots saved to {REPORTS_DIR}")

    # 9. Save -------------------------------------------------------------
    section("8. SAVE")
    joblib.dump({"pipeline": final_pipe, "threshold": thr}, MODELS_DIR / "fraud_model.joblib")
    results = {"cv_comparison": cv_table.round(4).to_dict(orient="records"),
               "selected_model": best_name, "best_params": search.best_params_,
               "threshold": thr, "test_at_0.5": at_default, "test_at_tuned": at_tuned,
               "test_pr_auc": round(float(average_precision_score(y_test, test_proba)), 4),
               "test_roc_auc": round(float(roc_auc_score(y_test, test_proba)), 4)}
    (REPORTS_DIR / "fraud_results.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"Saved pipeline + threshold to {MODELS_DIR / 'fraud_model.joblib'}")
    print(f"Saved metrics to {REPORTS_DIR / 'fraud_results.json'}")


if __name__ == "__main__":
    main()