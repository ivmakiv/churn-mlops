import joblib
import pytest

from churn.data import generate_customers
from churn.features import build_pipeline, split_xy


@pytest.fixture(scope="session")
def customers():
    return generate_customers(3000, seed=1)


@pytest.fixture(scope="session")
def model(customers):
    settings = {
        "model": "random_forest",
        "random_forest": {
            "n_estimators": 60,
            "max_depth": 6,
            "min_samples_leaf": 5,
        },
    }
    X, y = split_xy(customers.iloc[:2000])
    return build_pipeline(settings, seed=0).fit(X, y)


@pytest.fixture(scope="session")
def model_file(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(model, path)
    (path.parent / "metadata.json").write_text('{"version": "test"}', encoding="utf-8")
    return path
