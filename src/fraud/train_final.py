"""Train the FINAL chosen model and save it for serving.

The model choice and settings come from the notebook experiments
(Logistic Regression, C=10, threshold 0.50). This script just rebuilds
that model reproducibly, so CI/CD can run it without a notebook.

Run from the project root:
    python -m src.fraud.make_data
    python -m src.fraud.train_final
"""
import json

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.common.config import DATA_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from src.fraud.features import build_preprocessor

MODEL_VERSION = "1.0.0"
BEST_C = 10
THRESHOLD = 0.50
TARGET = "is_fraud"


def main() -> None:
    df = pd.read_csv(DATA_DIR / "fraud_synthetic.csv")
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", LogisticRegression(C=BEST_C, class_weight="balanced",
                                     max_iter=1000, random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    metrics = {
        "model_version": MODEL_VERSION,
        "threshold": THRESHOLD,
        "test_pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "test_precision": round(float(precision_score(y_test, pred)), 4),
        "test_recall": round(float(recall_score(y_test, pred)), 4),
        "test_f1": round(float(f1_score(y_test, pred)), 4),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "threshold": THRESHOLD, "version": MODEL_VERSION},
                MODELS_DIR / "fraud_model.joblib")
    (REPORTS_DIR / "fraud_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {MODELS_DIR / 'fraud_model.joblib'}")


if __name__ == "__main__":
    main()
