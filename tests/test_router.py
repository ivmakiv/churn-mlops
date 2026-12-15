"""Tests of the canary router, with fake backends (httpx.MockTransport): no server needed."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from churn.router import Guardrail, bucket, create_app

# One valid customer; the tests copy it with different ids.
CUSTOMER = {
    "tenure_months": 3,
    "monthly_charges": 95.0,
    "contract": "month-to-month",
    "payment_method": "electronic-check",
    "internet_service": "fiber",
    "support_calls": 5,
    "is_senior": 0,
}


def backends(canary_fails: bool = False) -> httpx.MockTransport:
    """A champion (version 2) and a canary (version 3) that answer like the real API."""

    # MockTransport replaces the network: every HTTP call of the router lands in this
    # function, which tells the two backends apart by their port (8001 and 8002).
    def handler(request: httpx.Request) -> httpx.Response:
        rows = json.loads(request.content)["customers"]  # the customers sent by the router
        if request.url.port == 8002 and canary_fails:  # simulate a broken canary
            return httpx.Response(500, json={"detail": "boom"})
        version = "3" if request.url.port == 8002 else "2"
        # One prediction per customer, in the format of the real API.
        preds = [
            {"customer_id": r["customer_id"], "churn_probability": 0.9, "churn": True} for r in rows
        ]
        return httpx.Response(200, json={"model_version": version, "predictions": preds})

    return httpx.MockTransport(handler)


def customers(n: int) -> list[dict]:
    # Distinct ids: the canary assignment is computed from the customer id.
    return [{**CUSTOMER, "customer_id": f"C{i:04d}"} for i in range(n)]


def router(percent: int, canary_fails: bool = False, **guard) -> TestClient:
    """A router in front of the fake backends, with `percent` % of the customers to the canary."""
    # **guard: the guardrail settings of each test (window, error rate, minimum calls).
    app = create_app(
        "http://champion:8001",
        "http://canary:8002",
        percent,
        guardrail=Guardrail(**guard),
        transport=backends(canary_fails),
    )
    return TestClient(app)


def test_the_assignment_is_stable_and_close_to_the_percentage():
    # Sticky assignment: computing the bucket twice gives the same answer for every customer.
    rows = customers(2000)
    assert [bucket(r) for r in rows] == [bucket(r) for r in rows]  # same customer, same bucket
    # sha256 spreads ids uniformly over 100 buckets: about 25 % fall below 25.
    share = sum(bucket(r) < 25 for r in rows) / len(rows)
    assert 0.22 < share < 0.28


def test_canary_share_and_order_are_respected():
    # 400 customers through a 25 % canary: about a quarter must be answered by version 3,
    # and the client must get its predictions in the order it sent the customers.
    with router(25) as c:
        body = c.post("/predict", json={"customers": customers(400)}).json()
    preds = body["predictions"]
    # The router splits the batch in two and merges the answers back in the original order.
    assert [p["customer_id"] for p in preds] == [f"C{i:04d}" for i in range(400)]
    canary = [p for p in preds if p["variant"] == "canary"]  # the customers sent to v3
    assert all(p["model_version"] == "3" for p in canary)
    assert 0.18 < len(canary) / 400 < 0.32  # 25 % +/- the noise of 400 customers


def test_zero_percent_sends_nobody_to_the_canary():
    # At 0 % the router behaves exactly like the champion alone.
    with router(0) as c:
        preds = c.post("/predict", json={"customers": customers(100)}).json()["predictions"]
    assert {p["variant"] for p in preds} == {"champion"}


def test_a_failing_canary_is_hidden_from_clients_then_rolled_back():
    # A canary that always answers 500: its customers are re-sent to the champion (fail
    # safe), and after min_calls the error rate trips the guardrail (rollback to 0 %).
    with router(50, canary_fails=True, min_calls=5, max_error_rate=0.1) as c:
        for _ in range(5):
            r = c.post("/predict", json={"customers": customers(20)})
            assert r.status_code == 200  # clients never see the canary's errors
            assert {p["variant"] for p in r.json()["predictions"]} == {"champion"}
        status = c.get("/router").json()  # the state of the router after the 5 batches
        metrics = c.get("/metrics").text  # and the rollback counter seen by Prometheus
    assert status["rolled_back"] is True and status["percent"] == 0
    assert "churn_router_rollbacks_total 1.0" in metrics


@pytest.mark.parametrize("percent", [-1, 101])
def test_the_canary_percentage_is_validated(percent):
    # A percentage outside 0..100 is refused (422) instead of breaking the assignment.
    with router(0) as c:
        assert c.put("/router/canary", json={"percent": percent}).status_code == 422


def test_moving_the_canary_clears_a_rollback():
    # After a rollback, a human decision (PUT /router/canary) restarts the canary.
    with router(50, canary_fails=True, min_calls=1, max_error_rate=0.0) as c:
        c.post("/predict", json={"customers": customers(20)})  # one failed call: rollback
        assert c.get("/router").json()["rolled_back"] is True
        status = c.put("/router/canary", json={"percent": 5}).json()
    assert status["percent"] == 5 and status["rolled_back"] is False
