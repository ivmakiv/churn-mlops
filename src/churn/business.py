"""The business view of the model: calibration, profit curve and decision threshold.

    python -m churn.business --model models/champion/model.joblib --data data/processed/test.csv

ROC AUC says how well customers are *ranked*. The retention team needs two more answers:
are the probabilities *calibrated* (does "30 %" mean 30 %?), and *which customers to call*
given the cost of a call, the value of a retained customer and a weekly capacity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from churn.config import load_params
from churn.features import split_xy


def calibration_table(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Mean predicted probability vs observed churn rate, per probability bin."""
    # 10 equal-width bins of probability: [0, 0.1), [0.1, 0.2), ..., [0.9, 1].
    edges = np.linspace(0, 1, bins + 1)
    # digitize gives the bin index of each probability; clip puts 1.0 in the last bin.
    which = np.clip(np.digitize(proba, edges[1:-1]), 0, bins - 1)
    # Per bin: what the model predicted on average, what really happened, and how many
    # customers (bins with few customers are noisy: weigh them, do not over-read them).
    df = pd.DataFrame({"bin": which, "proba": proba, "y": y})
    table = df.groupby("bin").agg(
        predicted=("proba", "mean"), observed=("y", "mean"), count=("y", "size")
    )
    return table.reset_index(drop=True)


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """Weighted mean gap between predicted and observed rates (0 = perfectly calibrated)."""
    table = calibration_table(y, proba, bins)
    weights = table["count"] / table["count"].sum()  # each bin counts for its share of customers
    # The gap of each bin, weighted by its share of customers.
    return float((weights * (table["predicted"] - table["observed"]).abs()).sum())


def profit_curve(
    y: np.ndarray, proba: np.ndarray, call_cost: float, retained_value: float, success_rate: float
) -> pd.DataFrame:
    """Expected profit of calling the top-k customers ranked by risk, for every k."""
    order = np.argsort(-proba)  # highest risk first: the order in which the team calls
    churners_called = np.cumsum(np.asarray(y)[order])  # churners reached after k calls
    k = np.arange(1, len(y) + 1)  # number of calls made: 1, 2, ..., n
    # Each call costs call_cost; each churner reached is retained with probability
    # success_rate and is then worth retained_value.
    profit = churners_called * success_rate * retained_value - k * call_cost
    return pd.DataFrame(
        {
            "k": k,
            # Calling the top k = flagging everyone at or above the k-th probability.
            "threshold": np.asarray(proba)[order],
            "precision": churners_called / k,  # share of churners among the k called
            # share of all churners reached (max(..., 1) avoids a division by zero)
            "recall": churners_called / max(int(np.sum(y)), 1),
            "profit": profit,
        }
    )


def decide(y: np.ndarray, proba: np.ndarray, business: dict[str, Any]) -> dict[str, Any]:
    """Best number of calls without and with the capacity of the team."""
    curve = profit_curve(
        y, proba, business["call_cost"], business["retained_value"], business["success_rate"]
    )
    # Scale the weekly capacity to the size of the evaluated sample: 300 calls for 5 000
    # customers is 60 calls for 1 000 test customers.
    capacity = int(round(len(y) * business["weekly_capacity"] / business["customer_base"]))
    best = curve.loc[curve["profit"].idxmax()]  # what an unlimited team would do
    within = curve[curve["k"] <= capacity]  # what the real team can do
    best_cap = within.loc[within["profit"].idxmax()]  # the best plan the team can afford

    # One decision, rounded for the report.
    def row(r: pd.Series) -> dict[str, float]:
        return {
            "calls": int(r["k"]),
            "threshold": round(float(r["threshold"]), 4),
            "precision": round(float(r["precision"]), 4),
            "recall": round(float(r["recall"]), 4),
            "profit": round(float(r["profit"]), 1),
        }

    return {"unconstrained": row(best), "capacity": capacity, "with_capacity": row(best_cap)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibration and business threshold")
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports/business.json"))
    args = parser.parse_args()

    # Costs, value, success rate and capacity come from params.yaml, agreed with the
    # retention team, never hard-coded.
    business = load_params()["business"]
    X, y = split_xy(pd.read_csv(args.data))
    proba = joblib.load(args.model).predict_proba(X)[:, 1]  # P(churn) for each customer

    report = {
        # Calibration first (can the probabilities be trusted?), then the decision.
        "brier_score": round(float(brier_score_loss(y, proba)), 4),
        "expected_calibration_error": round(expected_calibration_error(y, proba), 4),
        "mean_predicted": round(float(proba.mean()), 4),
        "observed_rate": round(float(np.mean(y)), 4),
        **decide(y, proba, business),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    # The same report, on screen and in reports/business.json.
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
