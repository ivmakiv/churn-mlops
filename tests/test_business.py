"""Tests of the business layer: calibration, profit curve, bootstrap comparison."""

import numpy as np
import pytest

from churn.business import decide, expected_calibration_error, profit_curve

# The business parameters of params.yaml, copied so the tests do not read the file.
BUSINESS = {
    "call_cost": 5.0,
    "retained_value": 300.0,
    "success_rate": 0.3,
    "weekly_capacity": 300,
    "customer_base": 5000,
}


def test_perfectly_calibrated_probabilities_have_no_calibration_error():
    # Each customer churns with exactly the predicted probability: the observed rate of
    # every bin equals its mean prediction, so the ECE must be close to 0.
    rng = np.random.default_rng(0)
    proba = rng.uniform(size=50_000)
    y = rng.uniform(size=50_000) < proba  # outcomes drawn with exactly these probabilities
    assert expected_calibration_error(y, proba) < 0.01


def test_overconfident_probabilities_are_detected():
    # The predictions spread from 0 to 1 while every customer churns half of the time:
    # the bins near 0 and near 1 are far from their observed rate of 0.5.
    rng = np.random.default_rng(0)
    proba = rng.uniform(size=20_000)
    y = rng.uniform(size=20_000) < 0.5  # the truth is always 50 %
    assert expected_calibration_error(y, proba) > 0.2


def test_profit_curve_counts_calls_and_churners():
    # Four customers whose profit can be computed by hand; row k of the curve = k + 1 calls.
    y = np.array([1, 0, 1, 0])
    proba = np.array([0.9, 0.8, 0.7, 0.1])
    curve = profit_curve(y, proba, call_cost=5, retained_value=300, success_rate=0.3)
    # calling the top 3 reaches 2 churners: 2 x 0.3 x 300 - 3 x 5 = 165
    assert curve.loc[2, "profit"] == pytest.approx(165.0)
    assert curve["recall"].iloc[-1] == 1.0  # calling everybody reaches every churner


def test_capacity_is_respected(model, customers):
    test = customers.iloc[2000:]
    # Probabilities of customers the fixture model never saw.
    proba = model.predict_proba(test.drop(columns=["churn", "customer_id"]))[:, 1]
    decision = decide(test["churn"].to_numpy(), proba, BUSINESS)
    # Never plan more calls than the team can make, and a constraint never adds profit.
    assert decision["with_capacity"]["calls"] <= decision["capacity"]
    assert decision["with_capacity"]["profit"] <= decision["unconstrained"]["profit"]


def test_bootstrap_finds_no_difference_between_identical_models():
    stats = pytest.importorskip("churn.stats")  # churn/stats.py is created in Lab 2.4
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    proba = rng.uniform(size=500)
    # The same model twice: the difference must be 0 and the interval must contain 0.
    result = stats.paired_bootstrap(y, proba, proba, n_resamples=200)
    assert result["difference"] == 0 and result["ci_low"] <= 0 <= result["ci_high"]


def test_bootstrap_detects_a_clearly_better_model():
    stats = pytest.importorskip("churn.stats")  # churn/stats.py is created in Lab 2.4
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 800)
    noise = rng.uniform(size=800)
    good = 0.7 * y + 0.3 * noise  # a score that follows the label closely
    random = noise  # a score unrelated to the label
    result = stats.paired_bootstrap(y, random, good, n_resamples=300)
    # The whole interval is far above 0, and "good" wins on every resample.
    assert result["ci_low"] > 0.2 and result["prob_b_better"] == 1.0
