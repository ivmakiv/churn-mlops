"""Canary router: send a stable share of customers to the challenger, watch, roll back.

    CHAMPION_URL=http://localhost:8001 CANARY_URL=http://localhost:8002 CANARY_PERCENT=10 \\
        uvicorn churn.router:app --port 8000

The router sits in front of two prediction APIs (Lab 3.1), one per model version:

* each customer is assigned to a variant by a hash of its id, so the same customer always
  gets the same model (no flickering decisions between two calls);
* a canary failure never reaches the client: the customers of a failed canary call are
  served by the champion instead;
* a guardrail watches the last canary calls and rolls the canary back to 0 % automatically
  when their error rate exceeds the limit;
* PUT /router/canary changes the percentage (5, 25, 100...) without redeploying anything.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from churn.api import PredictRequest

# The two variants: the values of the label "variant" in the answers and the metrics.
CHAMPION, CANARY = "champion", "canary"


def bucket(customer: dict[str, Any]) -> int:
    """A stable number in [0, 100) for a customer: same customer, same bucket, everywhere.

    SHA-256 (not Python's hash(), which changes at every process start) of the customer id,
    or of the whole row when there is no id.
    """
    key = customer.get("customer_id") or json.dumps(customer, sort_keys=True)
    # The hash is a 256-bit number: modulo 100 gives a bucket, uniform over 0..99. A
    # customer in bucket 7 is in the canary at 10 % and at 25 %: raising the percentage
    # only adds customers, it never moves one back and forth between the models.
    return int(hashlib.sha256(str(key).encode()).hexdigest(), 16) % 100


class Guardrail:
    """Error rate of the last ``window`` canary calls; trips above ``max_error_rate``."""

    def __init__(self, window: int = 50, max_error_rate: float = 0.05, min_calls: int = 20):
        self.outcomes: deque[bool] = deque(maxlen=window)  # True = the call failed
        self.max_error_rate, self.min_calls = max_error_rate, min_calls

    def record(self, failed: bool) -> None:
        # deque(maxlen=window): the oldest outcome drops out, only recent calls count.
        self.outcomes.append(failed)

    @property
    def error_rate(self) -> float:
        # Share of failed calls among the recent ones (True counts as 1, False as 0).
        return sum(self.outcomes) / len(self.outcomes) if self.outcomes else 0.0

    def tripped(self) -> bool:
        # Never decide on a handful of calls: one early error would end every canary.
        return len(self.outcomes) >= self.min_calls and self.error_rate > self.max_error_rate


class CanarySetting(BaseModel):
    """Body of PUT /router/canary: a percentage outside 0..100 is refused with a 422."""

    percent: int = Field(ge=0, le=100)


def create_app(
    champion_url: str | None = None,
    canary_url: str | None = None,
    percent: int | None = None,
    guardrail: Guardrail | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build the router. Every argument left to None is read from an environment variable.

    ``transport`` lets the tests replace the network by fake backends.
    """
    # Where the two APIs listen: the arguments (tests) or the environment (production).
    champion_url = champion_url or os.environ.get("CHAMPION_URL", "http://localhost:8001")
    canary_url = canary_url or os.environ.get("CANARY_URL", "http://localhost:8002")
    # The mutable state of the router, shown by GET /router: the canary share, and why
    # it was rolled back, if it was.
    state = {
        "percent": int(os.environ.get("CANARY_PERCENT", "0")) if percent is None else percent,
        "rolled_back": False,
        "reason": None,
    }
    guard = guardrail or Guardrail()  # default limits: 5 % errors over 50 calls, 20 minimum

    # A registry per app (not the global one): tests can create several routers in one
    # process without "duplicated timeseries" errors. Every metric has a "variant"
    # label, so Grafana draws the champion and the canary side by side.
    registry = CollectorRegistry()
    calls = Counter(
        "churn_router_calls_total", "Backend calls", ["variant", "outcome"], registry=registry
    )
    customers_total = Counter(
        "churn_router_customers_total", "Customers served", ["variant"], registry=registry
    )
    latency = Histogram(
        "churn_router_backend_latency_seconds", "Backend latency", ["variant"], registry=registry
    )
    churners = Counter(
        "churn_router_predicted_churners_total",
        "Predicted churners",
        ["variant"],
        registry=registry,
    )
    percent_gauge = Gauge("churn_router_canary_percent", "Current canary share", registry=registry)
    rollbacks = Counter("churn_router_rollbacks_total", "Automatic rollbacks", registry=registry)
    percent_gauge.set(state["percent"])  # the gauge starts at the configured percentage

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # One connection pool for the life of the router (keep-alive to both backends).
        async with httpx.AsyncClient(transport=transport, timeout=5.0) as client:
            app.state.client = client
            yield

    app = FastAPI(title="Churn canary router", lifespan=lifespan)

    async def call(variant: str, url: str, rows: list[dict], headers: dict) -> dict | None:
        """POST a sub-batch to one backend; None if it failed (error status or exception)."""
        start = time.perf_counter()  # to measure the latency of this backend
        try:
            r = await app.state.client.post(
                f"{url}/predict", json={"customers": rows}, headers=headers
            )
            ok = r.status_code == 200
        except httpx.HTTPError:  # the backend is down, refused the connection or timed out
            ok = False
        latency.labels(variant).observe(time.perf_counter() - start)
        calls.labels(variant, "ok" if ok else "error").inc()
        return r.json() if ok else None  # None tells the caller to fall back

    def rollback(reason: str) -> None:
        # Automatic, immediate and visible: 0 % canary, a reason for the humans, a metric
        # for the alert. Restarting the canary is a human decision (PUT /router/canary).
        state.update(percent=0, rolled_back=True, reason=reason)
        percent_gauge.set(0)
        rollbacks.inc()

    @app.post("/predict")
    async def predict(payload: PredictRequest, request: Request) -> dict:
        # The same contract as the API (PredictRequest): invalid customers get a 422 here,
        # before any backend is called. model_dump turns each customer back into a dict.
        rows = [c.model_dump() for c in payload.customers]
        # Forward the tracing and authentication headers to the backends.
        headers = {
            k: v for k, v in request.headers.items() if k.lower() in {"x-request-id", "x-api-key"}
        }
        # Split the batch: one sub-batch per variant, remembering each row's position.
        to_canary = [bucket(r) < state["percent"] for r in rows]
        groups = {
            CHAMPION: [i for i, c in enumerate(to_canary) if not c],
            CANARY: [i for i, c in enumerate(to_canary) if c],
        }

        results: dict[int, dict] = {}  # position in the request -> prediction
        # The canary is called first: if it fails, its customers can still join the
        # champion's sub-batch, and the client gets one complete answer.
        if groups[CANARY]:
            answer = await call(CANARY, canary_url, [rows[i] for i in groups[CANARY]], headers)
            guard.record(answer is None)  # one more outcome for the guardrail window
            if answer is None:
                # Fail safe: the champion serves these customers instead.
                groups[CHAMPION] += groups[CANARY]
                groups[CANARY] = []
                if guard.tripped():
                    rollback(
                        f"canary error rate {guard.error_rate:.0%} over the last "
                        f"{len(guard.outcomes)} calls"
                    )
            else:
                # Put each canary prediction back at the position of its customer.
                for i, pred in zip(groups[CANARY], answer["predictions"], strict=True):
                    results[i] = {
                        **pred,
                        "variant": CANARY,
                        "model_version": answer["model_version"],
                    }
        if groups[CHAMPION]:
            ids = sorted(groups[CHAMPION])  # sorted: failed canary rows were appended at the end
            answer = await call(CHAMPION, champion_url, [rows[i] for i in ids], headers)
            if answer is None:
                # No fallback for the champion: 502 Bad Gateway tells the client that the
                # router works but the model behind it does not.
                return Response(
                    status_code=502,
                    content='{"detail": "champion unavailable"}',
                    media_type="application/json",
                )
            # Same as for the canary: each prediction goes back to its position.
            for i, pred in zip(ids, answer["predictions"], strict=True):
                results[i] = {**pred, "variant": CHAMPION, "model_version": answer["model_version"]}

        # Business guardrail material: customers and predicted churners per variant.
        for pred in results.values():
            customers_total.labels(pred["variant"]).inc()
            churners.labels(pred["variant"]).inc(int(pred["churn"]))
        return {"predictions": [results[i] for i in range(len(rows))]}  # original order

    @app.get("/router")
    def status() -> dict:
        """The current state, with what the guardrail sees: for humans and for scripts."""
        return {
            **state,
            "canary_error_rate": round(guard.error_rate, 3),
            "canary_calls_watched": len(guard.outcomes),
        }

    @app.put("/router/canary")
    def set_canary(setting: CanarySetting) -> dict:
        """Move the canary: 0 (off), 5, 25, 100 (full switch). Clears a previous rollback."""
        state.update(percent=setting.percent, rolled_back=False, reason=None)
        guard.outcomes.clear()  # the new canary starts with a clean error history
        percent_gauge.set(setting.percent)
        return status()

    @app.get("/health")
    def health() -> dict[str, str]:
        # Liveness of the router itself; it does not call the backends.
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        # The router's own metrics, per variant, in the Prometheus text format.
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


# The application uvicorn serves (uvicorn churn.router:app), configured by the environment.
app = create_app()
