"""Tests of the drift metrics on distributions whose answer we know."""

import numpy as np
import pandas as pd

from churn.data import generate_customers
from churn.monitoring import (
    domain_classifier_drift,
    drift_report,
    psi_categorical,
    psi_numeric,
)

# Strategy: build samples whose drift is known by construction (same distribution, or a
# known shift), and check that each metric gives the expected answer. Seeded generators
# make every test deterministic.


# --- PSI on one feature -------------------------------------------------------------


def test_psi_is_near_zero_for_the_same_distribution():
    rng = np.random.default_rng(0)
    # Two samples of the same normal distribution: only sampling noise separates them.
    a, b = pd.Series(rng.normal(size=5000)), pd.Series(rng.normal(size=5000))
    assert psi_numeric(a, b) < 0.02


def test_psi_detects_a_shift():
    rng = np.random.default_rng(0)
    # The mean moves by one standard deviation: well above the 0.2 "significant" line.
    a, b = pd.Series(rng.normal(size=5000)), pd.Series(rng.normal(1.0, 1.0, size=5000))
    assert psi_numeric(a, b) > 0.2


def test_categorical_psi_handles_a_new_category():
    # "z" never appears in the reference: PSI must not divide by zero, and must flag it.
    a = pd.Series(["x"] * 50 + ["y"] * 50)
    b = pd.Series(["x"] * 40 + ["y"] * 40 + ["z"] * 20)
    assert psi_categorical(a, b) > 0.2


# --- The whole report: the decision "dataset drift or not" ------------------------------


def test_no_dataset_drift_on_fresh_data_from_the_same_distribution():
    # A normal week (another seed, same market): no false alarm.
    report = drift_report(generate_customers(3000, seed=1), generate_customers(1000, seed=2))
    assert report["dataset_drift"] is False


def test_dataset_drift_after_the_price_increase():
    # drift=1.0: the price increase of Day 4. The report must name the culprit.
    report = drift_report(
        generate_customers(3000, seed=1), generate_customers(1000, seed=2, drift=1.0)
    )
    assert "monthly_charges" in report["drifted_features"]
    assert report["dataset_drift"] is True


# --- Multivariate drift: the domain classifier -----------------------------------------


def test_domain_classifier_sees_no_difference_between_two_normal_samples():
    # A classifier that cannot tell reference from current scores an AUC near 0.5.
    report = domain_classifier_drift(
        generate_customers(1500, seed=1), generate_customers(800, seed=2)
    )
    assert report["domain_auc"] < 0.6 and report["drift"] is False


def test_domain_classifier_detects_and_locates_the_price_increase():
    report = domain_classifier_drift(
        generate_customers(1500, seed=1), generate_customers(800, seed=2, drift=1.0)
    )
    assert report["drift"] is True
    # Its feature importances point to what changed: bills (and the calls they cause).
    top = [f["feature"] for f in report["top_features"]]
    assert "monthly_charges" in top or "support_calls" in top


# --- Performance estimated without labels ---------------------------------------------


def test_estimated_performance_matches_reality_without_drift(model):
    from sklearn.metrics import precision_score

    from churn.features import FEATURES
    from churn.monitoring import estimate_performance

    # Without drift, a calibrated model's own probabilities predict its precision: the
    # estimate (no labels used) must be close to the real value (labels used).
    week = generate_customers(3000, seed=31, duplicates=False)
    est = estimate_performance(model, week)
    real = precision_score(week["churn"], model.predict_proba(week[FEATURES])[:, 1] >= 0.5)
    assert abs(est["expected_precision"] - real) < 0.05
    assert abs(est["expected_churn_rate"] - week["churn"].mean()) < 0.03
