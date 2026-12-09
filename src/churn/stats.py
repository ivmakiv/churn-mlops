"""Statistics for comparing models: paired bootstrap of a metric difference.

A difference of 0.01 in ROC AUC on 600 customers may be pure luck. The paired bootstrap
resamples the *same* customers for both models many times and looks at how the
difference varies: if its 95 % interval contains 0, the data does not tell them apart.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def paired_bootstrap(
    y: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = roc_auc_score,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Distribution of metric(b) - metric(a) over bootstrap resamples of the rows."""
    # Plain arrays: pandas Series would be indexed by label, not by position.
    y, proba_a, proba_b = np.asarray(y), np.asarray(proba_a), np.asarray(proba_b)
    rng = np.random.default_rng(seed)  # seeded: the same data always gives the same interval
    n = len(y)
    # One difference per resample: the distribution we look at.
    diffs = []
    for _ in range(n_resamples):
        # Draw n row indices WITH replacement: a "new" evaluation set of the same size.
        # The SAME indices are used for both models: that is what makes it paired.
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():  # a resample with one class only has no AUC
            continue
        # Positive: model b is better on this resample; negative: model a is.
        diffs.append(metric(y[idx], proba_b[idx]) - metric(y[idx], proba_a[idx]))
    diffs = np.array(diffs)
    # Percentile interval: the central 95 % of the resampled differences.
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        # The observed difference on the real data, and its 95 % interval.
        "difference": round(float(metric(y, proba_b) - metric(y, proba_a)), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        # Share of resamples where b wins: 0.5 means the data cannot tell them apart.
        "prob_b_better": round(float((diffs > 0).mean()), 3),
    }
