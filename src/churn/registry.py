"""Model registry operations: register, promote, export.

    python -m churn.registry register            # new version + alias "challenger"
    python -m churn.registry promote             # promote the challenger if it is better
    python -m churn.registry promote --data data/production/labeled.csv
    python -m churn.registry promote --bootstrap   # the gain must be statistically clear
    python -m churn.registry export --alias champion --out models/champion
    python -m churn.registry alias champion 1    # move an alias by hand (rollback)

Aliases are movable labels on model versions: the serving image is always built from
``models:/churn-classifier@champion``, so a rollback is just moving the alias back.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd

from churn.config import load_params
from churn.evaluate import compute_metrics
from churn.features import split_xy
from churn.stats import paired_bootstrap

# Aliases are movable names on model versions. Consumers always ask for an alias, never
# for a version number, so that promotion and rollback are a single alias move.
CHAMPION, CHALLENGER = "champion", "challenger"


def client():
    """An MLflow client on the tracking server of the environment (SQLite by default)."""
    import mlflow

    # MLflow is imported inside the functions: it is a training dependency, absent from
    # the serving image, and importing churn.registry must not require it.
    from mlflow import MlflowClient

    # The environment chooses the server: a SQLite file on a laptop, a URL in a team.
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return MlflowClient()


def alias_version(c, name: str, alias: str):
    """Return the model version that carries ``alias``, or None."""
    from mlflow.exceptions import MlflowException

    try:
        # MLflow raises when the alias does not exist yet; None is easier to test.
        return c.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def register(name: str) -> None:
    """Create a new version from the last trained model and mark it as the challenger."""
    import mlflow

    # metadata.json (written by train.py) links the DVC output to its MLflow model.
    metadata = json.loads(Path("models/metadata.json").read_text())
    # The test metrics written by evaluate.py, copied as tags of the new version.
    metrics = json.loads(Path("reports/metrics.json").read_text())
    c = client()
    version = mlflow.register_model(metadata["model_uri"], name)  # a new, immutable version
    # Tags make the version self-describing in the registry UI: test metrics, commit.
    for key, value in metrics.items():
        c.set_model_version_tag(name, version.version, f"test_{key}", str(value))
    c.set_model_version_tag(name, version.version, "git_commit", metadata["git_commit"])
    # The new version becomes @challenger: it serves nobody until it is promoted.
    c.set_registered_model_alias(name, CHALLENGER, version.version)
    print(f"registered {name} version {version.version} as @{CHALLENGER}")


def promote(name: str, data: Path, min_delta: float, bootstrap: bool = False) -> None:
    """Compare challenger and champion on the same data; move @champion if justified.

    With ``bootstrap``, the challenger must win with statistical confidence: the lower
    bound of the 95 % interval of the ROC AUC difference must exceed ``min_delta``.
    """
    import mlflow

    c = client()
    # Read who is who: the candidate, then the model in production.
    challenger = alias_version(c, name, CHALLENGER)
    if challenger is None:
        sys.exit("no @challenger version: run 'register' first")
    champion = alias_version(c, name, CHAMPION)
    if champion is None:  # the very first model: nothing to compare with
        c.set_registered_model_alias(name, CHAMPION, challenger.version)
        print(f"no champion yet: version {challenger.version} becomes @{CHAMPION}")
        return
    if champion.version == challenger.version:  # idempotent: safe to run twice
        print(f"version {champion.version} is already @{CHAMPION}: nothing to do")
        return

    # Both models are scored on the SAME data, with the SAME code: their stored test
    # metrics come from different data versions and are not comparable.
    # Recent labelled data; by default the test set (see --data).
    df = pd.read_csv(data)
    X, y = split_xy(df)
    proba, scores = {}, {}
    # Load each model through its alias, exactly as production would.
    for alias in (CHAMPION, CHALLENGER):
        model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
        proba[alias] = model.predict_proba(X)[:, 1]  # kept for the paired bootstrap
        scores[alias] = compute_metrics(model, df)["roc_auc"]
    print(
        f"on {data}: champion v{champion.version} roc_auc={scores[CHAMPION]}, "
        f"challenger v{challenger.version} roc_auc={scores[CHALLENGER]}"
    )
    if bootstrap:
        # Resample the same rows for both models: the difference is measured with its noise.
        test = paired_bootstrap(y, proba[CHAMPION], proba[CHALLENGER])
        print(
            f"bootstrap: difference {test['difference']:+.4f}, 95 % interval "
            f"[{test['ci_low']:+.4f}, {test['ci_high']:+.4f}], "
            f"P(challenger better) = {test['prob_b_better']}"
        )
        # Strict rule: even the pessimistic end of the interval must beat the margin.
        wins = test["ci_low"] > min_delta
    else:
        # Simple rule: the observed difference must reach the margin.
        wins = scores[CHALLENGER] >= scores[CHAMPION] + min_delta
    # The decision: move the alias (promotion) or leave it (the champion stays).
    if wins:
        c.set_registered_model_alias(name, CHAMPION, challenger.version)
        # Keep the history readable: the old champion records who replaced it.
        c.set_model_version_tag(name, champion.version, "replaced_by", challenger.version)
        print(f"PROMOTED: version {challenger.version} is now @{CHAMPION}")
    else:
        print(f"KEPT: champion stays version {champion.version}")


def export(name: str, alias: str, out: Path) -> None:
    """Write the model behind ``alias`` as a plain joblib file for the serving image."""
    import mlflow

    c = client()
    # Which version is behind the alias now?
    version = alias_version(c, name, alias)
    if version is None:
        sys.exit(f"no @{alias} version of {name}")
    # Load through the registry (skops, trusted types only), then write a plain joblib
    # file: the serving image needs neither MLflow nor access to the tracking server.
    model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    # models/champion/ by default
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    # The version travels with the file: the API returns it with every prediction.
    metadata = {
        "model_name": name,
        "version": version.version,
        "alias": alias,
        "run_id": version.run_id,
        "tags": version.tags,
    }
    # indent=2: a readable file, and a readable diff when it changes.
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"exported {name} v{version.version} (@{alias}) to {out}")


def set_alias(name: str, alias: str, version: str) -> None:
    """Move an alias by hand: the rollback command."""
    c = client()
    # Remember where the alias pointed, to print it: the log documents the rollback.
    previous = alias_version(c, name, alias)
    c.set_registered_model_alias(name, alias, version)
    was = f" (was version {previous.version})" if previous else ""
    print(f"@{alias} now points to version {version}{was}")


def main() -> None:
    params = load_params()
    # churn-classifier, from params.yaml
    name = params["mlflow"]["model_name"]
    parser = argparse.ArgumentParser(description="Model registry operations")
    # One sub-command per operation, like git: register, promote, export, alias.
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("register")
    p = sub.add_parser("promote")
    p.add_argument("--data", type=Path, default=Path(params["data"]["processed_dir"]) / "test.csv")
    # The margin the challenger must beat the champion by (0: any gain).
    p.add_argument("--min-delta", type=float, default=0.0)
    p.add_argument("--bootstrap", action="store_true", help="require a significant gain")
    e = sub.add_parser("export")
    e.add_argument("--alias", default=CHAMPION)
    e.add_argument("--out", type=Path, default=Path("models/champion"))
    a = sub.add_parser("alias")
    a.add_argument("alias")
    a.add_argument("version")
    args = parser.parse_args()

    # Dispatch to the function of the chosen sub-command.
    if args.command == "register":
        register(name)
    elif args.command == "promote":
        promote(name, args.data, args.min_delta, args.bootstrap)
    elif args.command == "export":
        export(name, args.alias, args.out)
    else:
        set_alias(name, args.alias, args.version)


if __name__ == "__main__":
    main()
