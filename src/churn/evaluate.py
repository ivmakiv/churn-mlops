"""Stage 3 of the pipeline: measure the model on the held-out test set.

Writes reports/metrics.json (read by ``dvc metrics``), logs the same numbers to the
MLflow run of the model, and fails when ROC AUC is below the quality gate.

    python -m churn.evaluate
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from churn.config import load_params
from churn.features import split_xy

REPORTS_DIR = Path("reports")  # metrics.json goes there


def compute_metrics(model: Any, df: pd.DataFrame, threshold: float = 0.5) -> dict[str, float]:
    """Ranking metric (ROC AUC) and decision metrics at ``threshold``, rounded to 4 digits.

    Reused by the registry (promotion) and the monitoring (performance on recent data),
    so that every comparison of the course uses exactly the same definitions.
    """
    X, y = split_xy(df)
    proba = model.predict_proba(X)[:, 1]  # probability of the positive class (churn)
    pred = (proba >= threshold).astype(int)  # the decision: call the customer or not
    metrics = {
        # ROC AUC uses the probabilities: it measures ranking, whatever the threshold.
        "roc_auc": roc_auc_score(y, proba),
        # The others use the decisions: they change when the threshold changes.
        "f1": f1_score(y, pred),
        # zero_division=0: a model that never predicts churn gets precision 0, not an error.
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "accuracy": accuracy_score(y, pred),
    }
    return {name: round(float(value), 4) for name, value in metrics.items()}


def log_to_mlflow(run_id: str, metrics: dict[str, float]) -> None:
    """Add the test metrics to the run that trained the model (one run = one model)."""
    import mlflow  # imported here: the API and the tests do not need MLflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})


def main() -> None:
    params = load_params()
    # The held-out test set: never seen by training, used once here.
    test = pd.read_csv(Path(params["data"]["processed_dir"]) / "test.csv")
    model = joblib.load("models/model.joblib")  # the output of the train stage
    metrics = compute_metrics(model, test, params["evaluate"]["threshold"])

    # metrics.json is a DVC "metrics" output: small, kept in Git, compared with
    # "dvc metrics diff" between commits and in pull requests.
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    metadata = json.loads(Path("models/metadata.json").read_text())
    log_to_mlflow(metadata["run_id"], metrics)
    # One summary line in the logs of DVC and CI.
    print("evaluate:", ", ".join(f"{k}={v}" for k, v in metrics.items()))

    # The quality gate: a non-zero exit code fails "dvc repro", hence the CI job, hence
    # the merge. The metrics are written first, so that the failure can be investigated.
    gate = params["evaluate"]["min_roc_auc"]  # 0.75 in params.yaml
    if metrics["roc_auc"] < gate:
        print(f"QUALITY GATE FAILED: roc_auc {metrics['roc_auc']} < {gate}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
