"""Data drift and performance monitoring.

Compares a *current* sample (production traffic) with the *reference* sample the model
was trained on, feature by feature.

    python -m churn.monitoring --current logs/predictions.jsonl
    python -m churn.monitoring --current data/production/labeled.csv --fail-on-drift

Population Stability Index (PSI), the usual rule of thumb:
    PSI < 0.1  no significant change | 0.1-0.2  moderate change | > 0.2  significant drift
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# scipy.stats: the Kolmogorov-Smirnov and chi-squared tests.
from scipy import stats

# The same feature lists as the model: we monitor exactly what the model reads.
from churn.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

# Added to every share before the logarithm: an empty bin would otherwise give ln(0).
EPS = 1e-6


def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI with bins cut on the quantiles of the reference distribution."""
    # Missing values are left out: a rise of missing values is a data-quality alert of its
    # own (check_batch), not a shift of the distribution.
    ref, cur = reference.dropna().to_numpy(), current.dropna().to_numpy()
    # Deciles of the REFERENCE: each bin holds 10 % of the training data, so the bins
    # adapt to the distribution (equal-width bins would leave the tails almost empty).
    # np.unique merges equal edges, for discrete features such as support_calls.
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    # Open the outer bins: current values outside the training range still count.
    edges[0], edges[-1] = -np.inf, np.inf
    # Share of rows in each bin, for each sample (each array sums to 1).
    ref_share = np.histogram(ref, edges)[0] / len(ref)
    cur_share = np.histogram(cur, edges)[0] / len(cur)
    return _psi(ref_share, cur_share)


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """PSI with one bin per category; a category new in production gets its own bin."""
    # sorted(): a deterministic order of the categories, whatever Python's set ordering.
    categories = sorted(set(reference.dropna()) | set(current.dropna()))
    # value_counts(normalize=True): the share of each category; reindex adds the missing
    # categories with a share of 0, so both arrays have the same bins in the same order.
    ref_share = reference.value_counts(normalize=True).reindex(categories, fill_value=0)
    cur_share = current.value_counts(normalize=True).reindex(categories, fill_value=0)
    return _psi(ref_share.to_numpy(), cur_share.to_numpy())


def _psi(ref_share: np.ndarray, cur_share: np.ndarray) -> float:
    """sum over bins of (c - r) x ln(c / r): always >= 0, 0 for identical distributions."""
    # EPS keeps the logarithm finite when a bin is empty in one of the two samples.
    ref_share, cur_share = ref_share + EPS, cur_share + EPS
    # (c - r) and ln(c / r) always have the same sign: every term is positive.
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    psi_threshold: float = 0.2,
    share_threshold: float = 0.25,
) -> dict[str, Any]:
    """Per-feature drift, plus a dataset-level verdict.

    The decision uses PSI (an effect size). p-values are reported for information: with
    thousands of rows, statistical tests flag even tiny, harmless differences.
    """
    # One entry per feature: its scores, its means (numbers only) and its verdict.
    features: dict[str, dict[str, Any]] = {}
    for col in NUMERIC_FEATURES:
        psi = psi_numeric(reference[col], current[col])
        # Two-sample Kolmogorov-Smirnov: largest gap between the two cumulative distributions.
        # Small p-value: the two samples probably come from different distributions.
        p_value = stats.ks_2samp(reference[col].dropna(), current[col].dropna()).pvalue
        features[col] = {
            "type": "numeric",
            "psi": round(psi, 4),
            "ks_p_value": round(float(p_value), 4),
            "reference_mean": round(float(reference[col].mean()), 3),
            "current_mean": round(float(current[col].mean()), 3),
            "drift": psi > psi_threshold,
        }
    for col in CATEGORICAL_FEATURES:
        psi = psi_categorical(reference[col], current[col])
        # Contingency table "sample (reference / current) x category" for a chi-squared test.
        table = pd.crosstab(
            np.r_[np.zeros(len(reference)), np.ones(len(current))],
            np.r_[reference[col].to_numpy(), current[col].to_numpy()],
        )
        # Small p-value: the shares of the categories differ between the two samples.
        p_value = stats.chi2_contingency(table).pvalue
        features[col] = {
            "type": "categorical",
            "psi": round(psi, 4),
            "chi2_p_value": round(float(p_value), 4),
            "drift": psi > psi_threshold,
        }

    # Dataset-level verdict: drift when at least share_threshold of the features drifted
    # (one drifting feature among seven is a "watch", two or more is an investigation).
    drifted = [name for name, f in features.items() if f["drift"]]
    # Share of the monitored features that drifted.
    share = len(drifted) / len(features)
    return {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drifted_features": drifted,
        "drift_share": round(share, 3),
        "dataset_drift": share >= share_threshold,
        "features": features,
    }


def domain_classifier_drift(
    reference: pd.DataFrame, current: pd.DataFrame, seed: int = 0, threshold: float = 0.6
) -> dict[str, Any]:
    """Multivariate drift: can a classifier tell reference rows from current rows?

    Per-feature tests miss changes in *combinations* of features (for example, the same
    prices but now paid by different contracts). Train a model to predict "is this row
    from the current window?": a cross-validated ROC AUC near 0.5 means the two samples
    are indistinguishable; well above 0.5 means drift, and the most important features of
    that classifier say where it is.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline

    from churn.features import FEATURES, RatioFeatures, build_preprocessor

    # The "domain" label: 0 = row from the reference, 1 = row from the current window.
    # Stack both samples; ignore_index renumbers the rows 0..n-1.
    X = pd.concat([reference[FEATURES], current[FEATURES]], ignore_index=True)
    y = np.r_[np.zeros(len(reference)), np.ones(len(current))]
    # Same feature engineering as the churn model, so that it can see the same signals;
    # class_weight="balanced" because the two samples rarely have the same size.
    clf = Pipeline(
        [
            ("ratios", RatioFeatures()),
            ("preprocess", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=6,
                    random_state=seed,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    # Stratified folds keep the reference/current proportion in every fold.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    # Cross-validated: a classifier always separates its own training rows a little.
    auc = float(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc").mean())
    # Refit on everything only to read which features separate the two samples best.
    clf.fit(X, y)
    # Names after preprocessing, such as num__monthly_charges or cat__contract_two-year.
    names = clf.named_steps["preprocess"].get_feature_names_out()
    importances = clf.named_steps["model"].feature_importances_
    # The three features that separate the samples best: where to start investigating.
    top = sorted(zip(names, importances, strict=True), key=lambda t: -t[1])[:3]
    return {
        "domain_auc": round(auc, 4),
        "drift": auc > threshold,
        "top_features": [
            {"feature": n.split("__")[-1], "importance": round(float(i), 3)} for n, i in top
        ],
    }


def performance_report(
    model: Any, labeled: pd.DataFrame, reference_auc: float | None = None, max_drop: float = 0.05
) -> dict[str, Any]:
    """When ground truth has arrived, measure the real performance of the served model."""
    from churn.evaluate import compute_metrics

    # Same metric definitions as the offline evaluation, on the labelled recent data.
    metrics = compute_metrics(model, labeled)
    report: dict[str, Any] = {
        "metrics": metrics,
        "actual_churn_rate": round(float(labeled[TARGET].mean()), 4),
    }
    if reference_auc is not None:
        report["reference_roc_auc"] = reference_auc
        # Degraded = more than max_drop below the offline score: smaller gaps are within the
        # sampling noise of a few hundred customers (see the bootstrap of Lab 2.4).
        report["degraded"] = metrics["roc_auc"] < reference_auc - max_drop
    return report


def estimate_performance(model: Any, current: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Expected precision, recall and churn rate WITHOUT labels, from the probabilities.

    If the model is calibrated, a customer scored 0.8 churns 80 % of the time, so the
    expected number of churners among the flagged customers is the sum of their scores.
    This is the idea behind confidence-based performance estimation (CBPE, NannyML).
    It holds under data drift; under concept drift the probabilities themselves are wrong
    and the estimate stays optimistic: always confirm with real labels.
    """
    from churn.features import FEATURES

    # Column 1 of predict_proba: the probability of churn of each customer.
    proba = model.predict_proba(current[FEATURES])[:, 1]
    # The customers the model would flag (and the team would call).
    flagged = proba >= threshold
    return {
        # Expected precision: the mean probability of the flagged customers.
        # Expected recall: expected churners flagged / expected churners in total.
        "expected_precision": round(float(proba[flagged].mean()), 4) if flagged.any() else 0.0,
        "expected_recall": round(float(proba[flagged].sum() / proba.sum()), 4),
        "expected_churn_rate": round(float(proba.mean()), 4),
    }


def load_table(path: Path) -> pd.DataFrame:
    """Read the API's prediction log (JSON lines) or a CSV export."""
    # lines=True: one JSON object per line, the format written by the API.
    return pd.read_json(path, lines=True) if path.suffix == ".jsonl" else pd.read_csv(path)


def main() -> None:
    # Command-line options; every one has a default except --current.
    parser = argparse.ArgumentParser(description="Drift and performance report")
    # The reference: the data the served model was trained on.
    parser.add_argument("--reference", type=Path, default=Path("data/processed/train.csv"))
    # The current window: the prediction log (no labels) or a labelled export.
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("reports/metrics.json"),
        help="offline test metrics, the baseline for performance drop",
    )
    parser.add_argument("--out", type=Path, default=Path("reports/drift.json"))
    parser.add_argument(
        "--multivariate",
        action="store_true",
        help="also run the domain-classifier test (multivariate drift)",
    )
    parser.add_argument(
        "--estimate",
        action="store_true",
        help="estimate precision and recall from the probabilities (no labels needed)",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="exit with code 1 when retraining is recommended",
    )
    args = parser.parse_args()

    # 1. Drift of the inputs: always computed, labels are not needed.
    reference, current = load_table(args.reference), load_table(args.current)
    report: dict[str, Any] = {"drift": drift_report(reference, current)}
    # 2. Optional extras, enabled by their flags.
    if args.multivariate:
        report["multivariate"] = domain_classifier_drift(reference, current)
    if args.estimate:
        report["estimated"] = estimate_performance(joblib.load(args.model), current)
    # 3. Real performance, only when the current file contains the labels (the churn column).
    if TARGET in current.columns:
        baseline = None
        if args.metrics.exists():
            baseline = json.loads(args.metrics.read_text())["roc_auc"]
        report["performance"] = performance_report(joblib.load(args.model), current, baseline)

    # The full report as JSON (kept as an artefact: the history of the monitoring).
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    # A readable summary in the terminal: one line per feature, then the verdicts.
    print(f"{'feature':<18}{'PSI':>8}  drift")
    for name, f in report["drift"]["features"].items():
        print(f"{name:<18}{f['psi']:>8.3f}  {'YES' if f['drift'] else '-'}")
    drift = report["drift"]
    print(f"dataset drift: {drift['dataset_drift']} ({drift['drift_share']:.0%} of features)")
    if "multivariate" in report:
        mv = report["multivariate"]
        top = ", ".join(f["feature"] for f in mv["top_features"])
        print(
            f"multivariate drift: {mv['drift']} (domain classifier AUC {mv['domain_auc']}, "
            f"most telling features: {top})"
        )
    if "estimated" in report:
        est = report["estimated"]
        print(
            f"estimated without labels: precision {est['expected_precision']}, "
            f"recall {est['expected_recall']}, churn rate {est['expected_churn_rate']}"
        )
    degraded = report.get("performance", {}).get("degraded", False)
    if "performance" in report:
        perf = report["performance"]
        print(
            f"roc_auc on current data: {perf['metrics']['roc_auc']} "
            f"(offline: {perf.get('reference_roc_auc')}) degraded: {degraded}"
        )

    # Recommend retraining when any signal fires: inputs, multivariate or performance.
    retrain = drift["dataset_drift"] or degraded or report.get("multivariate", {}).get("drift")
    print("RECOMMENDATION:", "retrain the model" if retrain else "no action needed")
    # Exit code 1 makes a CI job or a scheduled workflow fail, and alert someone.
    if args.fail_on_drift and retrain:
        sys.exit(1)


if __name__ == "__main__":
    main()
