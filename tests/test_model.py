"""Model tests: quality against a baseline, and behavioural tests (Ribeiro et al., 2020).

Behavioural tests check what the model has learned, the way unit tests check code:
  * invariance: changing an irrelevant input must not change the prediction;
  * directional expectation: changing a meaningful input must move it the expected way.
"""

import numpy as np
import pytest

from churn.evaluate import compute_metrics
from churn.features import FEATURES


@pytest.fixture
def test_set(customers):
    # The 1 000 customers the "model" fixture never saw (it trains on the first 2 000).
    return customers.iloc[2000:]


# --- Quality: is the model good enough, and better than doing nothing? ---------------


def test_model_beats_the_quality_gate(model, test_set):
    # The same threshold as min_roc_auc in params.yaml.
    assert compute_metrics(model, test_set)["roc_auc"] > 0.75


def test_model_beats_a_trivial_baseline(model, test_set):
    # "Nobody churns" is right for ~73 % of customers: the model must do at least as well.
    always_stay_accuracy = 1 - test_set["churn"].mean()
    assert compute_metrics(model, test_set)["accuracy"] >= always_stay_accuracy


def test_probabilities_are_valid(model, test_set):
    # One probability per customer, each between 0 and 1: what the API promises its callers.
    proba = model.predict_proba(test_set[FEATURES])[:, 1]
    assert proba.shape == (len(test_set),)
    assert np.all((proba >= 0) & (proba <= 1))


# --- Behaviour: has the model learned what the business expects? --------------------


def test_invariance_to_customer_id(model, test_set):
    # Invariance: an identifier carries no information; changing it changes nothing.
    rows = test_set.head(20).copy()
    before = model.predict_proba(rows[FEATURES])[:, 1]
    rows["customer_id"] = "SOMEONE-ELSE"
    after = model.predict_proba(rows[FEATURES])[:, 1]
    np.testing.assert_allclose(before, after)  # equal up to floating-point noise


def test_more_support_calls_increase_churn_risk(model, test_set):
    # Directional expectation: unhappy customers call support, and leave more often.
    # Compare averages over 200 customers: one customer alone can move either way.
    rows = test_set.head(200).copy()
    base = model.predict_proba(rows[FEATURES])[:, 1].mean()
    rows["support_calls"] += 5
    assert model.predict_proba(rows[FEATURES])[:, 1].mean() > base


def test_two_year_contract_lowers_churn_risk(model, test_set):
    # Directional expectation: a long commitment makes churn less likely.
    # This is the test that names the bug when "contract" disappears from the features.
    rows = test_set.head(200).copy()
    rows["contract"] = "month-to-month"
    monthly = model.predict_proba(rows[FEATURES])[:, 1].mean()
    rows["contract"] = "two-year"
    assert model.predict_proba(rows[FEATURES])[:, 1].mean() < monthly


def test_missing_total_charges_is_handled(model, test_set):
    # New customers arrive without a total: the pipeline must still answer, without NaN.
    rows = test_set.head(5).copy()
    rows["total_charges"] = np.nan
    assert not np.isnan(model.predict_proba(rows[FEATURES])).any()


def test_no_large_gap_between_seniors_and_others(model, test_set):
    # Two slices of the same test set: seniors and everyone else.
    seniors = test_set[test_set["is_senior"] == 1]
    others = test_set[test_set["is_senior"] == 0]
    # The same metric code on each slice; the gap must stay below 0.10.
    gap = compute_metrics(model, seniors)["roc_auc"] - compute_metrics(model, others)["roc_auc"]
    assert abs(gap) < 0.10


def test_equal_opportunity_for_seniors(model, test_set):
    # Equal opportunity compares the recall: among real churners only...
    churners = test_set[test_set["churn"] == 1]
    # ...who would be called (flagged at the decision threshold)?
    called = model.predict_proba(churners[FEATURES])[:, 1] >= 0.5
    senior = churners["is_senior"].to_numpy() == 1
    # Recall of seniors minus recall of the others: the mean of a boolean is a share.
    gap = called[senior].mean() - called[~senior].mean()
    assert abs(gap) < 0.10
