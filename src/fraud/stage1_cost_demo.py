import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)
from src.common.config import COST_FN, COST_FP


def summarise(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "strategy": name,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "total_cost": fn * COST_FN + fp * COST_FP,
    }


def main() -> None:
    n_fraud, n_legit = 100, 9_900
    y_true = np.array([1] * n_fraud + [0] * n_legit)
    X_dummy = np.zeros((len(y_true), 1))

    always_legit = DummyClassifier(strategy="most_frequent").fit(X_dummy, y_true)
    pred_legit = always_legit.predict(X_dummy)

    pred_all_fraud = np.ones_like(y_true)

    pred_model = np.zeros_like(y_true)
    pred_model[:80] = 1
    pred_model[n_fraud:n_fraud + 300] = 1

    rows = [
        summarise("Always 'legit' (dummy)", y_true, pred_legit),
        summarise("Flag everything", y_true, pred_all_fraud),
        summarise("Hypothetical model", y_true, pred_model),
    ]
    pd.set_option("display.width", 120)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()