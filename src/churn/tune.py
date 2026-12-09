"""Hyperparameter search with Optuna, every trial tracked as a nested MLflow run.

    python -m churn.tune --trials 20

The best parameters are printed and saved to reports/best_params.yaml: copy them into
params.yaml, then ``dvc repro`` retrains the final model with them.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn.config import load_params
from churn.features import build_pipeline, split_xy


def suggest(trial: Any) -> dict[str, Any]:
    """The search space: which model, and the hyperparameters of that model."""
    # The algorithm itself is a hyperparameter; each one then has its own sub-space
    # (a "conditional" search space, natural for TPE).
    model = trial.suggest_categorical("model", ["logistic_regression", "random_forest"])
    if model == "logistic_regression":
        # log=True: C spans 4 orders of magnitude, sample it uniformly on a log scale.
        hyper = {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    else:
        hyper = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        }
    return {"model": model, model: hyper}


def main() -> None:
    import mlflow
    import optuna

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trials", type=int, default=20
    )  # the search budget: number of configurations tried
    args = parser.parse_args()

    params = load_params()
    # The search only ever sees the training set: the test set stays for the final check.
    X, y = split_xy(pd.read_csv(Path(params["data"]["processed_dir"]) / "train.csv"))
    # The same folds for every trial: differences between trials come from the
    # hyperparameters, not from a lucky split.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=params["seed"])

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    # A separate experiment ("churn-tuning"): the search does not clutter the main runs.
    mlflow.set_experiment(params["mlflow"]["experiment"] + "-tuning")

    def objective(trial: optuna.Trial) -> float:
        """Train one configuration; Optuna maximises the returned value."""
        train_params = suggest(trial)
        # nested=True: each trial is a child of the "optuna-search" parent run.
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            pipeline = build_pipeline(train_params, params["seed"])
            # The score of this configuration: mean ROC AUC over the 5 folds.
            auc = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc").mean()
            mlflow.log_params(trial.params)
            mlflow.log_metric("cv_roc_auc", auc)
        return auc

    optuna.logging.set_verbosity(optuna.logging.WARNING)  # one line per trial is too much output
    with mlflow.start_run(run_name="optuna-search"):
        # A seeded sampler makes the whole search reproducible.
        sampler = optuna.samplers.TPESampler(seed=params["seed"])
        # TPE learns from past trials which regions of the space look promising.
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=args.trials)
        # The parent run summarises the search: the best parameters and their score.
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_roc_auc", study.best_value)

    # Written to a file, never applied automatically: a human reviews the change of
    # params.yaml in a pull request.
    best = dict(study.best_params)
    # Reshape the flat Optuna result into the nested layout of params.yaml.
    model = best.pop("model")
    result = {"model": model, model: best}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/best_params.yaml").write_text(yaml.safe_dump({"train": result}))
    print(f"best cv_roc_auc={study.best_value:.4f} with {result}")


if __name__ == "__main__":
    main()
