"""API tests with FastAPI's TestClient: no server needed, the app runs in-process."""

import json

import joblib
import pytest
from fastapi.testclient import TestClient

from churn.api import create_app

# One valid customer, as the CRM sends it. Tests derive invalid variants from it with
# {**CUSTOMER, field: value}, so each test changes exactly one thing.
CUSTOMER = {
    "customer_id": "C1",
    "tenure_months": 3,
    "monthly_charges": 95.0,
    "total_charges": 285.0,
    "contract": "month-to-month",
    "payment_method": "electronic-check",
    "internet_service": "fiber",
    "support_calls": 5,
    "is_senior": 0,
}


@pytest.fixture
def client(model_file, tmp_path):
    # create_app is a factory: each test gets a fresh app, with its own metrics and its
    # own prediction log in a temporary folder (tests never share state).
    app = create_app(model_path=model_file, prediction_log=tmp_path / "predictions.jsonl")
    with TestClient(app) as c:  # the "with" runs the startup code (model loading)
        yield c


def test_health(client):
    # Liveness: the cheap endpoint used by Docker and Kubernetes answers "ok".
    assert client.get("/health").json() == {"status": "ok"}


def test_model_endpoint_reports_the_version(client):
    # The model_file fixture writes a metadata.json with version "test" next to the model.
    assert client.get("/model").json()["version"] == "test"


def test_predict_returns_one_probability_per_customer(client):
    # A batch of two different customers: answers come back in the same order.
    other = {**CUSTOMER, "customer_id": "C2", "contract": "two-year", "tenure_months": 60}
    response = client.post("/predict", json={"customers": [CUSTOMER, other]})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "test"  # every answer says which model made it
    assert [p["customer_id"] for p in body["predictions"]] == ["C1", "C2"]
    assert all(0 <= p["churn_probability"] <= 1 for p in body["predictions"])  # valid probabilities


def test_total_charges_is_optional(client):
    # Both forms must work: the field absent, and the field explicitly null.
    customer = {k: v for k, v in CUSTOMER.items() if k != "total_charges"}
    assert client.post("/predict", json={"customers": [customer]}).status_code == 200
    customer["total_charges"] = None  # a new customer: no bill yet
    assert client.post("/predict", json={"customers": [customer]}).status_code == 200


@pytest.mark.parametrize(
    "field, value",
    [("tenure_months", -3), ("contract", "weekly"), ("is_senior", 5), ("unknown_field", 1)],
)
def test_invalid_input_is_rejected(client, field, value):
    # 422 Unprocessable Entity: Pydantic refused the body before the model was called.
    # "unknown_field" is rejected too (extra="forbid"): a typo never passes silently.
    response = client.post("/predict", json={"customers": [{**CUSTOMER, field: value}]})
    assert response.status_code == 422


def test_empty_batch_is_rejected(client):
    # min_length=1 in PredictRequest: a request without any customer is a client error.
    assert client.post("/predict", json={"customers": []}).status_code == 422


def test_metrics_are_exposed(client):
    # After one prediction, the counters Prometheus scrapes must show exactly one request.
    client.post("/predict", json={"customers": [CUSTOMER]})
    text = client.get("/metrics").text
    assert 'churn_api_requests_total{endpoint="/predict",status="200"} 1.0' in text
    assert "churn_prediction_probability_count 1.0" in text


def test_predictions_are_logged(client, tmp_path):
    # The log is JSON Lines: one record per customer, read back by the drift report.
    client.post("/predict", json={"customers": [CUSTOMER]})
    lines = (tmp_path / "predictions.jsonl").read_text().splitlines()
    record = json.loads(lines[-1])
    assert record["customer_id"] == "C1" and "churn_probability" in record


def test_shadow_model_is_scored_logged_but_never_returned(model_file, tmp_path):
    # The same model file as champion and shadow: the two probabilities must be equal, and
    # the shadow must appear in the log and the metrics, never in the response.
    log = tmp_path / "predictions.jsonl"
    app = create_app(model_path=model_file, prediction_log=log, shadow_model_path=model_file)
    with TestClient(app) as c:
        body = c.post("/predict", json={"customers": [CUSTOMER]}).json()
        metrics = c.get("/metrics").text
    assert "shadow" not in json.dumps(body)  # the client never sees the shadow model
    record = json.loads(log.read_text().splitlines()[-1])
    assert record["shadow_probability"] == record["churn_probability"]  # same model here
    assert "churn_shadow_abs_diff_count 1.0" in metrics
    assert "churn_shadow_disagreements_total 0.0" in metrics


def test_a_failing_shadow_model_never_breaks_predictions(model_file, tmp_path):
    # A "model" that is a string: predict_proba fails inside the shadow call. The client
    # must still get its answer; the failure is only counted.
    broken = tmp_path / "broken.joblib"
    joblib.dump("not a model", broken)
    app = create_app(model_path=model_file, shadow_model_path=broken)
    with TestClient(app) as c:
        assert c.post("/predict", json={"customers": [CUSTOMER]}).status_code == 200
        assert "churn_shadow_errors_total 1.0" in c.get("/metrics").text


def test_the_request_id_is_echoed_or_created(client):
    # A client-supplied id is kept (to follow a request across services); otherwise the
    # API creates one (uuid4().hex: 32 hexadecimal characters).
    sent = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert sent.headers["X-Request-ID"] == "abc123"
    assert len(client.get("/health").headers["X-Request-ID"]) == 32


def test_predict_requires_the_api_key_when_configured(model_file):
    # With api_key set, /predict needs the header X-API-Key: missing or wrong key: 401.
    with TestClient(create_app(model_path=model_file, api_key="s3cret")) as c:
        assert c.post("/predict", json={"customers": [CUSTOMER]}).status_code == 401
        wrong = c.post("/predict", json={"customers": [CUSTOMER]}, headers={"X-API-Key": "x"})
        assert wrong.status_code == 401
        ok = c.post("/predict", json={"customers": [CUSTOMER]}, headers={"X-API-Key": "s3cret"})
        assert ok.status_code == 200
        assert c.get("/health").status_code == 200  # health stays open for probes
