"""Online prediction service.

    uvicorn churn.api:app --reload                 # development
    MODEL_PATH=models/champion/model.joblib uvicorn churn.api:app --port 8000

Endpoints: GET /health, GET /model, POST /predict, GET /metrics (Prometheus format).
Set PREDICTION_LOG to a file path to append every prediction as one JSON line: this log
is the input of the drift report on Day 4.

Set SHADOW_MODEL_PATH to run a second model in *shadow mode*: it scores every request,
its predictions are logged and measured, but never returned to the client.

Set CHURN_API_KEY to require the header X-API-Key on /predict. Every response carries an
X-Request-ID (the client's, or a new one) and one JSON access-log line is written per
request (logger "churn.access").
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.security import APIKeyHeader
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from churn.features import FEATURES

# Two loggers: errors of the service, and one access-log line per request.
logger = logging.getLogger("churn.api")
access_logger = logging.getLogger("churn.access")
if not access_logger.handlers:  # one JSON object per line on stderr, ready for a log shipper
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    access_logger.addHandler(_handler)
    access_logger.setLevel(logging.INFO)  # INFO and above: one line per request
    access_logger.propagate = False  # not repeated by the root logger (no duplicate lines)


class Customer(BaseModel):
    """One customer, as sent by the CRM. Invalid values are rejected with HTTP 422."""

    model_config = ConfigDict(
        # A typo such as "tenure_month" must be an error, never a silently ignored field.
        extra="forbid",
        # The example shown (and pre-filled) in the interactive documentation on /docs.
        json_schema_extra={
            "examples": [
                {
                    "customer_id": "C042-000123",
                    "tenure_months": 5,
                    "monthly_charges": 89.9,
                    "total_charges": 449.5,
                    "contract": "month-to-month",
                    "payment_method": "electronic-check",
                    "internet_service": "fiber",
                    "support_calls": 4,
                    "is_senior": 0,
                }
            ]
        },
    )

    # The same rules as the pandera contract of Lab 1.2, enforced on every request.
    customer_id: str | None = None  # optional: only echoed back, never used by the model
    tenure_months: int = Field(ge=0, le=72)
    monthly_charges: float = Field(gt=0, le=500)
    total_charges: float | None = Field(default=None, ge=0)  # null for new customers
    # Literal restricts a category to its allowed values; the 422 error lists them.
    contract: Literal["month-to-month", "one-year", "two-year"]
    payment_method: Literal["card", "bank-transfer", "electronic-check"]
    internet_service: Literal["fiber", "dsl", "none"]
    support_calls: int = Field(ge=0, le=100)
    is_senior: Literal[0, 1]


class PredictRequest(BaseModel):
    # Batches amortise the fixed cost of a request; the upper bound protects the service
    # against a single huge request (memory, latency for everybody else).
    customers: list[Customer] = Field(min_length=1, max_length=1000)


# One answer per customer, in the order of the request.
class Prediction(BaseModel):
    customer_id: str | None
    churn_probability: float
    churn: bool


# What the client receives (also documented on /docs).
class PredictResponse(BaseModel):
    model_version: str  # every answer says which model produced it (lineage, audits)
    predictions: list[Prediction]


class Metrics:
    """Prometheus metrics, in a registry owned by the app (one per app, test-friendly)."""

    def __init__(self) -> None:
        # A private registry instead of the global default: each app created by the tests
        # has its own counters, and creating two apps never raises "duplicated timeseries".
        self.registry = CollectorRegistry()
        # Counters only go up; Prometheus computes rates from them with rate().
        self.requests = Counter(
            "churn_api_requests_total",
            "HTTP requests",
            ["endpoint", "status"],
            registry=self.registry,
        )
        # Histograms count observations in buckets: Prometheus derives percentiles
        # (p50, p95) from them with histogram_quantile().
        self.latency = Histogram(
            "churn_api_request_latency_seconds",
            "Request latency",
            ["endpoint"],
            registry=self.registry,
        )
        self.predictions = Counter(
            "churn_predictions_total", "Predictions by class", ["label"], registry=self.registry
        )
        # Create both label values at 0 now: a series that first appears with a non-zero
        # value hides its first increase from rate(), and a panel stays empty after a burst.
        for label in ("churn", "stay"):
            self.predictions.labels(label)
        self.probability = Histogram(
            "churn_prediction_probability",
            "Predicted churn probability",
            buckets=[i / 10 for i in range(1, 11)],
            registry=self.registry,
        )
        # One input feature exported as a metric: a cheap, real-time view of input drift.
        self.monthly_charges = Histogram(
            "churn_input_monthly_charges",
            "monthly_charges received (input drift)",
            buckets=[20, 40, 60, 80, 100, 120, 140],
            registry=self.registry,
        )
        # A gauge set to 1 with the version as a label: dashboards show which model serves.
        self.model_info = Gauge(
            "churn_model_info", "Model currently served", ["version"], registry=self.registry
        )
        self.shadow_disagreements = Counter(
            "churn_shadow_disagreements_total",
            "Customers for which the shadow model takes the other decision",
            registry=self.registry,
        )
        self.shadow_abs_diff = Histogram(
            "churn_shadow_abs_diff",
            "Absolute difference between shadow and served probabilities",
            buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
            registry=self.registry,
        )
        self.shadow_errors = Counter(
            "churn_shadow_errors_total", "Shadow model failures", registry=self.registry
        )


def create_app(
    model_path: str | Path | None = None,
    prediction_log: str | Path | None = None,
    threshold: float = 0.5,
    shadow_model_path: str | Path | None = None,
    api_key: str | None = None,
) -> FastAPI:
    """Build the prediction API.

    model_path: the model file; prediction_log: where to append one JSON line per
    prediction (no log if None); threshold: the probability above which ``churn`` is true;
    shadow_model_path: a second model scored in the background; api_key: the key required
    on /predict (open API if None).
    """
    # Every setting can be passed by the tests (arguments) or by the deployment
    # (environment variables): the same code runs in pytest, Docker and Kubernetes.
    model_path = Path(model_path or os.environ.get("MODEL_PATH", "models/model.joblib"))
    log_path = prediction_log or os.environ.get("PREDICTION_LOG")
    shadow_path = shadow_model_path or os.environ.get("SHADOW_MODEL_PATH")
    expected_key = api_key or os.environ.get("CHURN_API_KEY")
    # auto_error=False: a missing header gives None, so require_api_key decides (401).
    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_api_key(key: str | None = Security(key_header)) -> None:
        """No key configured: open API. Otherwise the header must match (constant time)."""
        if expected_key and not (key and secrets.compare_digest(key, expected_key)):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    # The metrics of THIS app; /metrics exposes them to Prometheus.
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once, before the server accepts any request: load the model here, never
        # per request (loading takes far longer than predicting). Because uvicorn only
        # answers once this function has reached "yield", /health cannot report "ok"
        # before the model is ready: the readiness probe of Kubernetes relies on it.
        app.state.model = joblib.load(model_path)
        # metadata.json sits next to the model (written by train.py or registry export).
        meta_file = model_path.with_name("metadata.json")
        app.state.metadata = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        # The version returned with every answer: the registry version, or the MLflow run
        # id for a model that was never registered (Lab 3.4), or "unknown".
        app.state.version = str(
            app.state.metadata.get("version") or app.state.metadata.get("run_id", "unknown")
        )
        # Publish which version serves: churn_model_info{version="..."} 1.
        metrics.model_info.labels(version=app.state.version).set(1)
        # Optional second model, scored on every request but never returned.
        app.state.shadow = joblib.load(shadow_path) if shadow_path else None
        yield  # the application runs while the context is open

    # lifespan=...: FastAPI runs the loading code above at startup.
    app = FastAPI(title="Churn prediction API", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        """Around every request: request id, latency, counters and one access-log line."""
        # Reuse the caller's id (so that one user action can be followed across systems),
        # or create one.
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)  # The endpoint runs here.
        elapsed = time.perf_counter() - start
        response.headers["X-Request-ID"] = request_id
        # for example /predict
        endpoint = request.url.path
        # Prometheus scrapes /metrics every few seconds: counting those calls would only
        # add noise to the dashboards.
        if endpoint != "/metrics":
            metrics.latency.labels(endpoint).observe(elapsed)
            metrics.requests.labels(endpoint, str(response.status_code)).inc()
            access_logger.info(
                json.dumps(
                    {
                        "request_id": request_id,
                        "method": request.method,
                        "path": endpoint,
                        "status": response.status_code,
                        "duration_ms": round(elapsed * 1000, 1),
                    }
                )
            )
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        # Liveness and readiness: cheap, no authentication, no model call.
        return {"status": "ok"}

    @app.get("/model")
    # Which model answers? The version plus everything metadata.json knows about it.
    def model_info(request: Request) -> dict:
        return {"version": request.app.state.version, **request.app.state.metadata}

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        # A plain "def" (not "async def"): FastAPI runs it in a thread pool, so the
        # CPU-bound prediction never blocks the event loop that accepts other requests.
        # When this code runs, Pydantic has already validated the whole body.
        # Validated Pydantic objects back to plain dicts, one per customer.
        rows = [c.model_dump() for c in payload.customers]
        # Same columns, same order as in training: the pipeline does the rest.
        X = pd.DataFrame(rows)[FEATURES]
        try:
            proba = request.app.state.model.predict_proba(X)[:, 1]
        except Exception as exc:
            # Never return internal details (paths, versions, data) to the client: log
            # them server-side, answer with a generic message.
            logger.exception("model inference failed")
            raise HTTPException(status_code=500, detail="model inference failed") from exc

        predictions = []
        # strict=True: raise if the lists differ in length instead of silently truncating.
        for row, p in zip(rows, proba, strict=True):
            label = bool(p >= threshold)  # the decision validated by the team (default 0.5)
            metrics.predictions.labels("churn" if label else "stay").inc()
            # Distribution of the outputs (prediction drift) and of one input (input drift).
            metrics.probability.observe(float(p))
            metrics.monthly_charges.observe(row["monthly_charges"])
            predictions.append(
                Prediction(
                    customer_id=row["customer_id"],
                    churn_probability=round(float(p), 4),
                    churn=label,
                )
            )

        # The shadow model (if any) is scored after the served one; its result only goes to
        # the metrics and the log, never into the response.
        shadow = _shadow_scores(request.app.state.shadow, X, proba)
        if log_path:  # the prediction log feeds the drift report of Day 4
            _append_log(Path(log_path), rows, proba, request.app.state.version, shadow)
        return PredictResponse(model_version=request.app.state.version, predictions=predictions)

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        # The text format Prometheus scrapes: one line per series, such as
        # churn_api_requests_total{endpoint="/predict",status="200"} 42.0
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    def _shadow_scores(shadow_model, X: pd.DataFrame, proba):
        """Score with the shadow model; any failure is counted and swallowed."""
        if shadow_model is None:  # SHADOW_MODEL_PATH not set: nothing to do
            return None
        try:
            shadow = shadow_model.predict_proba(X)[:, 1]  # the same features as the champion
        except Exception:
            # A broken challenger must never break production: count, log, move on.
            metrics.shadow_errors.inc()
            logger.exception("shadow model failed")
            return None
        for p_served, p_shadow in zip(proba, shadow, strict=True):
            # How far apart are the two probabilities? (a histogram: mean and quantiles)
            metrics.shadow_abs_diff.observe(abs(float(p_shadow) - float(p_served)))
            # Would the two models take a different decision for this customer?
            if (p_shadow >= threshold) != (p_served >= threshold):
                metrics.shadow_disagreements.inc()
        return shadow  # written to the prediction log, never sent to the client

    return app


def _append_log(path: Path, rows: list[dict], proba, version: str, shadow=None) -> None:
    """Append predictions to a JSON-lines file. A logging failure never fails a request."""
    # One timestamp for the whole batch, in UTC: logs from several servers stay comparable.
    now = datetime.now(UTC).isoformat(timespec="seconds")
    lines = []
    for i, (row, p) in enumerate(zip(rows, proba, strict=True)):
        record = {
            "timestamp": now,
            "model_version": version,
            **row,  # the inputs, exactly as received (customer_id included)
            "churn_probability": round(float(p), 4),
        }
        # The shadow score is logged, to compare the two models offline.
        if shadow is not None:
            record["shadow_probability"] = round(float(shadow[i]), 4)
        lines.append(json.dumps(record))
    try:
        # One write for the whole batch, in append mode ("a"): the file only grows.
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    # A full disk must not take predictions down: warn and keep serving.
    except OSError as exc:
        logger.warning("cannot write prediction log %s: %s", path, exc)


# The object uvicorn serves: "uvicorn churn.api:app" (module churn.api, variable app).
app = create_app()
