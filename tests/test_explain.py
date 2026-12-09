"""Tests of the explanations: sensible global ranking, exact local additivity."""

import numpy as np
import pytest

from churn.explain import global_importance
from churn.features import FEATURES, build_pipeline, split_xy


def test_permutation_importance_ranks_the_strong_signals_first(model, customers):
    # Rows 2000+ were not used to train the fixture model; 3 repeats keep the test fast.
    table = global_importance(model, customers.iloc[2000:], n_repeats=3)
    top3 = set(table["feature"].head(3))
    assert {"contract", "tenure_months"} <= top3  # the two strongest effects of the generator
    # A feature with almost no effect in the generator must score almost nothing.
    assert table.set_index("feature").loc["is_senior", "auc_drop"] < 0.02


def test_shap_contributions_add_up_to_the_prediction(customers):
    pytest.importorskip("shap")
    from churn.explain import explain_customers

    # A logistic regression: its SHAP values are exact on the log-odds scale.
    lr = {"model": "logistic_regression", "logistic_regression": {"C": 1.0}}
    model = build_pipeline(lr, 0).fit(*split_xy(customers.iloc[:2000]))
    rows = customers.iloc[2000:2005]
    explanations = explain_customers(model, customers.iloc[:300], rows)

    # The model's own output on the log-odds scale: log(P(churn) / P(stay)).
    log_odds = np.log(
        model.predict_proba(rows[FEATURES])[:, 1] / model.predict_proba(rows[FEATURES])[:, 0]
    )
    for e, expected in zip(explanations, log_odds, strict=True):
        # Additivity: base value + sum of contributions = the model's log-odds.
        assert e["output"] == pytest.approx(expected, abs=1e-3)
        assert set(e["contributions"]) <= set(FEATURES) | {"avg_monthly_spend", "calls_per_year"}
