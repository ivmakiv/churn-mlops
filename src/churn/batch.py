"""Batch scoring with a data contract: valid rows are scored, invalid rows quarantined.

python -m churn.batch --input data/production/week.csv --output reports/scores.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from churn.features import FEATURES
from churn.schema import check_batch, quarantine


def score(model, customers: pd.DataFrame, version: str | None) -> pd.DataFrame:
    """Probability of churn per customer, highest risk first (the order of the call list)."""
    # Keep only the id, add the probability and the version: the call list for the team.
    scores = customers[["customer_id"]].assign(
        churn_probability=model.predict_proba(customers[FEATURES])[:, 1].round(4),
        model_version=version,  # which model produced the list (lineage)
    )
    return scores.sort_values("churn_probability", ascending=False)


def main() -> None:
    # The first line of the module docstring doubles as the description of --help.
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quarantine", type=Path, default=Path("reports/quarantine.csv"))
    # By default the exported champion: batch and API serve the same model.
    parser.add_argument("--model", type=Path, default=Path("models/champion/model.joblib"))
    args = parser.parse_args()

    # The weekly CRM export, without labels.
    raw = pd.read_csv(args.input)
    # 1. Batch-level checks: an unusable file stops everything (BatchError).
    check_batch(raw)
    # 2. Row-level contract: invalid rows are set aside with their reason, not scored.
    valid, invalid = quarantine(raw[["customer_id", *FEATURES]])

    # 3. Score the valid rows with the exported champion and record its version.
    model = joblib.load(args.model)
    # The version, if the export wrote one.
    meta = args.model.with_name("metadata.json")
    version = json.loads(meta.read_text()).get("version") if meta.exists() else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Two outputs: the scores for the retention team, the quarantine for the CRM team.
    score(model, valid, version).to_csv(args.output, index=False)
    args.quarantine.parent.mkdir(parents=True, exist_ok=True)
    invalid.to_csv(args.quarantine, index=False)
    print(
        f"batch: {len(valid)} scored ({args.output}), {len(invalid)} quarantined "
        f"({args.quarantine})"
    )


if __name__ == "__main__":
    main()
