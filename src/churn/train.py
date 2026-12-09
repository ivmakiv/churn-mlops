"""Stage 2 of the pipeline: train the model and track the run with MLflow.

python -m churn.train
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from churn.config import load_params
from churn.features import FEATURES, build_pipeline, split_xy

MODEL_DIR = Path("models")  # the declared output folder of the stage
# The only Python types skops may rebuild when MLflow loads the model back: our own
# transformer and the tree structure of scikit-learn. Anything else is refused.
TRUSTED_TYPES = ["churn.features.RatioFeatures", "sklearn.tree._tree.Tree"]


def train_model(train: pd.DataFrame, params: dict[str, Any]) -> tuple[Pipeline, float]:
    """Fit the pipeline on ``train``; return it with its 5-fold cross-validated ROC AUC."""
    X, y = split_xy(train)  # the features and the label, nothing else
    pipeline = build_pipeline(params["train"], params["seed"])
    # Cross-validation on the training set only: the test set stays untouched for the
    # final evaluation. shuffle + random_state make the folds reproducible.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=params["seed"])
    cv_auc = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc").mean()
    # cross_val_score fits copies of the pipeline: fit the real one on all the training data.
    pipeline.fit(X, y)
    return pipeline, float(cv_auc)


def git_commit() -> str:
    """Short hash of the current commit, for lineage ("unknown" outside a Git repository)."""
    try:
        out = subprocess.run(
            # check=True raises if git fails; capture_output keeps the hash out of the terminal.
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    import mlflow
    from mlflow.models import infer_signature

    params = load_params()
    train_path = Path(params["data"]["processed_dir"]) / "train.csv"  # written by prepare.py
    train = pd.read_csv(train_path)

    # The tracking server comes from the environment (a team server in CI or production),
    # with a local SQLite file as the default for the labs.
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(params["mlflow"]["experiment"])  # created on first use

    model_name = params["train"]["model"]  # random_forest or logistic_regression
    # Everything logged inside this block belongs to the same run.
    with mlflow.start_run(run_name=model_name) as run:
        pipeline, cv_auc = train_model(train, params)

        # Parameters: the inputs of the run (logged once).
        mlflow.log_params(
            {"model": model_name, "seed": params["seed"], **params["train"].get(model_name, {})}
        )
        # Metrics: the results. Test metrics are added to this run by evaluate.py.
        mlflow.log_metric("cv_roc_auc", cv_auc)
        # Lineage: which code produced the run, and which data trained it (MLflow stores
        # the dataset's digest and schema, not the data itself).
        mlflow.set_tags({"git_commit": git_commit(), "stage": "train"})
        dataset = mlflow.data.from_pandas(
            train, source=str(train_path), targets="churn", name="train"
        )
        mlflow.log_input(dataset, context="training")

        # The signature records the expected input columns and types, and the output:
        # MLflow and serving tools use it to validate requests.
        X = train[FEATURES]  # a sample of the real inputs, to infer their types
        signature = infer_signature(X, pipeline.predict(X))
        # MLflow saves scikit-learn models with skops, which refuses to load unknown
        # Python types unless they are declared trusted (unlike pickle, which runs any code).
        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=X.head(3),
            serialization_format="skops",
            skops_trusted_types=TRUSTED_TYPES,
        )

    # The DVC output of the stage: the model file used by evaluate.py and by the API,
    # plus a small metadata file (kept in Git) that links it to its MLflow run.
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "model.joblib")  # one file: preprocessing + model
    metadata = {
        "model_name": params["mlflow"]["model_name"],
        "algorithm": model_name,
        "run_id": run.info.run_id,
        "model_uri": info.model_uri,
        "cv_roc_auc": round(cv_auc, 4),
        "train_rows": len(train),
        "git_commit": git_commit(),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),  # when, in UTC
        "features": FEATURES,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # The run id links this line of the logs to the run in the MLflow UI.
    print(f"train: {model_name} cv_roc_auc={cv_auc:.4f} run_id={run.info.run_id}")


if __name__ == "__main__":
    main()
