"""Explain the model: which features matter overall, and why one customer is flagged.

    python -m churn.explain --model models/model.joblib --data data/processed/test.csv
    python -m churn.explain --customer C042-001372

Two complementary tools:

* **Permutation importance** (global, model-agnostic): shuffle one feature at a time on
  held-out data and measure how much the ROC AUC drops. A feature the model ignores costs
  nothing when shuffled.
* **SHAP values** (local): split one prediction into a base value plus one contribution
  per feature. Contributions of the one-hot columns of a category are summed back into the
  original feature, so the retention team reads "contract", not "cat__contract_two-year".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from churn.features import CATEGORICAL_FEATURES, FEATURES, split_xy


def global_importance(
    model: Any, df: pd.DataFrame, n_repeats: int = 10, seed: int = 0
) -> pd.DataFrame:
    """Mean drop of ROC AUC when each raw feature is shuffled (on held-out data only)."""
    # Held-out data: importance measured on training rows rewards overfitting.
    X, y = split_xy(df)
    # The whole pipeline is permuted on RAW columns: the importance of "contract" includes
    # its three one-hot columns and its effect through the ratio features.
    result = permutation_importance(
        # n_repeats: each feature is shuffled 10 times; the mean and the spread are kept.
        # n_jobs=-1: the repeats run in parallel on every core.
        model,
        X,
        y,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=-1,
    )
    # One row per raw feature, most important first.
    table = pd.DataFrame(
        {"feature": FEATURES, "auc_drop": result.importances_mean, "std": result.importances_std}
    )
    return table.sort_values("auc_drop", ascending=False).reset_index(drop=True)


def _original_feature(transformed_name: str) -> str:
    """'cat__contract_two-year' -> 'contract'; 'num__tenure_months' -> 'tenure_months'."""
    # Drop the prefix added by the ColumnTransformer (num__, cat__).
    name = transformed_name.split("__", 1)[-1]
    # A one-hot column is named <feature>_<category>: map it back to its feature.
    for cat in CATEGORICAL_FEATURES:
        if name.startswith(cat + "_"):
            return cat
    return name


def explain_customers(model: Any, background: pd.DataFrame, customers: pd.DataFrame) -> list[dict]:
    """SHAP contributions per original feature, for each row of ``customers``.

    Linear models are explained on the log-odds scale (LinearExplainer), tree ensembles on
    the probability scale (TreeExplainer). In both cases: base value + sum of
    contributions = the model's output for that customer.
    """
    import shap  # an analysis dependency (train extra): never imported by the API

    # Explain the classifier in the space it actually sees: after the ratio features,
    # the scaling and the one-hot encoding of the pipeline.
    prep = model[:-1]  # every step but the last: the preprocessing
    clf = model.named_steps["model"]  # the last step: the classifier itself
    names = model.named_steps["preprocess"].get_feature_names_out()
    # The background sets the base value: the average output over typical customers.
    bg = prep.transform(background[FEATURES])
    xs = prep.transform(customers[FEATURES])

    # A linear model (logistic regression) has coefficients; a forest has trees.
    if hasattr(clf, "coef_"):
        # Independent masker over the whole background (default: 100 sampled rows).
        explainer = shap.LinearExplainer(clf, shap.maskers.Independent(bg, max_samples=len(bg)))
        values = explainer(xs).values  # log-odds contributions
        base = float(np.ravel(explainer.expected_value)[0])
        scale = "log-odds"
    else:
        # TreeExplainer computes exact SHAP values from the trees, fast, without a background.
        explainer = shap.TreeExplainer(clf)
        values = explainer.shap_values(xs)[..., 1]  # contributions to P(churn)
        base = float(np.ravel(explainer.expected_value)[1])
        scale = "probability"

    # One explanation per customer.
    out = []
    for i, cid in enumerate(customers.get("customer_id", pd.Series(range(len(customers))))):
        # Contributions per transformed column, labelled with their original feature...
        contrib = pd.Series(values[i], index=[_original_feature(n) for n in names])
        # ...then summed per feature and sorted by size, whatever their sign.
        grouped = contrib.groupby(level=0).sum().sort_values(key=np.abs, ascending=False)
        out.append(
            {
                "customer_id": cid,
                "scale": scale,
                "base_value": round(base, 4),
                # base + contributions = the model's output: the explanation adds up exactly.
                "output": round(base + float(grouped.sum()), 4),
                "contributions": {k: round(float(v), 4) for k, v in grouped.items()},
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Global and local explanations of the model")
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--background", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--customer", help="customer_id to explain (default: highest risk)")
    parser.add_argument("--out", type=Path, default=Path("reports/explanations.json"))
    args = parser.parse_args()

    # 1. Global view: which features matter overall.
    model = joblib.load(args.model)
    data = pd.read_csv(args.data)
    importance = global_importance(model, data)

    # 2. Local view: why one customer is flagged.
    if args.customer:
        row = data[data["customer_id"] == args.customer]
        if row.empty:
            raise SystemExit(f"unknown customer {args.customer}")
    else:  # by default, the customer at the top of the call list
        proba = model.predict_proba(data[FEATURES])[:, 1]
        row = data.iloc[[int(np.argmax(proba))]]
    # 300 training rows are a sufficient background for the expected value.
    background = pd.read_csv(args.background).sample(300, random_state=0)
    local = explain_customers(model, background, row)[0]

    # 3. Print both views, then save them as JSON for the call list or an audit.
    print("Global importance (ROC AUC drop when the feature is shuffled):")
    for r in importance.itertuples():
        print(f"  {r.feature:<18}{r.auc_drop:>8.4f}  +/- {r.std:.4f}")
    print(f"\nWhy is {local['customer_id']} flagged? ({local['scale']} scale)")
    print(f"  base value {local['base_value']:+.3f}")
    for feature, value in list(local["contributions"].items())[:5]:
        print(f"  {feature:<18}{value:+8.3f}")
    print(f"  = model output {local['output']:+.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"global": importance.round(4).to_dict("records"), "local": local}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
