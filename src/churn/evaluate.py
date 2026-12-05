import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from churn.config import load_params
from churn.features import split_xy


def compute_metrics(model, customers, threshold=0.5):
    X, y = split_xy(customers)
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y, probabilities),
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions),
        "f1": f1_score(y, predictions),
    }
    return {name: round(float(value), 4) for name, value in metrics.items()}


def main():
    params = load_params()
    settings = params["evaluate"]
    processed_dir = Path(params["data"]["processed_dir"])

    customers = pd.read_csv(processed_dir / "test.csv")
    model = joblib.load("models/model.joblib")
    metrics = compute_metrics(model, customers, settings["threshold"])

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print("evaluate:", metrics)

    minimum = settings["min_roc_auc"]
    if metrics["roc_auc"] < minimum:
        print(f"QUALITY GATE FAILED: roc_auc {metrics['roc_auc']} < {minimum}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
