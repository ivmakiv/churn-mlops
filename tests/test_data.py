import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from churn.data import generate_customers
from churn.prepare import clean, split
from churn.schema import RAW_SCHEMA, BatchError, check_batch, quarantine


def test_generator_is_deterministic():
    first = generate_customers(200, seed=3)
    second = generate_customers(200, seed=3)
    assert first.equals(second)


def test_cleaned_data_respects_the_contract(customers):
    RAW_SCHEMA.validate(clean(customers))


@pytest.mark.parametrize(
    "column, bad_value",
    [
        ("tenure_months", -1),
        ("contract", "weekly"),
        ("is_senior", 2),
        ("monthly_charges", -5.0),
    ],
)
def test_schema_rejects_invalid_values(customers, column, bad_value):
    broken = clean(customers).head(10).copy()
    broken[column] = broken[column].astype(object)
    broken.loc[0, column] = bad_value

    with pytest.raises(SchemaError):
        RAW_SCHEMA.validate(broken)


def test_clean_removes_duplicate_customers(customers):
    unique = clean(customers).head(50)
    with_duplicates = pd.concat([unique, unique.head(5)])
    assert len(clean(with_duplicates)) == 50


def test_split_keeps_customers_separate(customers):
    train, test = split(clean(customers), test_size=0.2, seed=0)
    assert len(test) == 600
    assert set(train["customer_id"]).isdisjoint(test["customer_id"])
    assert abs(train["churn"].mean() - test["churn"].mean()) < 0.01


def test_quarantine_keeps_good_rows_and_explains_bad_ones(customers):
    batch = clean(customers).head(200).drop(columns="churn")
    batch["contract"] = batch["contract"].astype(object)
    batch.loc[3, "contract"] = "weekly"
    batch.loc[7, "tenure_months"] = -1

    valid, invalid = quarantine(batch)

    assert len(valid) == 198
    assert sorted(invalid.index) == [3, 7]
    assert "contract" in invalid.loc[3, "reason"]
    assert "tenure_months" in invalid.loc[7, "reason"]


def test_raw_export_contains_duplicates_and_missing_totals(customers):
    missing_totals = customers["total_charges"].isna()
    assert customers["customer_id"].duplicated().any()
    assert missing_totals.any()
    assert (customers.loc[missing_totals, "tenure_months"] == 0).all()


def test_duplicated_ids_break_the_contract(customers):
    with pytest.raises(SchemaError):
        RAW_SCHEMA.validate(customers)


def test_churn_rate_is_realistic(customers):
    assert 0.15 < customers["churn"].mean() < 0.40


def test_drift_raises_prices():
    normal = generate_customers(2000, seed=5, drift=0.0)
    drifted = generate_customers(2000, seed=5, drift=1.0)
    assert drifted["monthly_charges"].mean() > normal["monthly_charges"].mean() + 10


def test_schema_rejects_inconsistent_total_charges(customers):
    broken = clean(customers).head(10).copy()
    broken.loc[0, "total_charges"] = 100_000.0

    with pytest.raises(SchemaError):
        RAW_SCHEMA.validate(broken)


def test_a_missing_column_cannot_be_quarantined(customers):
    batch = clean(customers).head(50).drop(columns=["churn", "contract"])

    with pytest.raises(SchemaErrors):
        quarantine(batch)


def test_batch_checks_reject_a_broken_export(customers):
    check_batch(customers)

    with pytest.raises(BatchError, match="rows"):
        check_batch(customers.head(10))

    with pytest.raises(BatchError, match="too empty"):
        check_batch(customers.assign(support_calls=None))
