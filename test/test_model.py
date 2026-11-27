"""Quality gate: CI fails if a retrained model is worse than our minimum bar."""
import json

from src.common.config import REPORTS_DIR


def test_model_meets_minimum_quality():
    metrics = json.loads((REPORTS_DIR / "fraud_metrics.json").read_text())
    assert metrics["test_pr_auc"] >= 0.30, "PR-AUC dropped below the agreed minimum"
    assert metrics["test_recall"] >= 0.70, "Model is missing too much fraud"
