"""Load test of the prediction API with Locust.

    uvx locust -f loadtest/locustfile.py --host http://localhost:8000 \
        --headless --users 50 --spawn-rate 10 --run-time 1m

Each simulated user sends a batch of 1 to 20 customers, waiting 0.1 to 0.5 s between
requests. Locust reports the request rate and the latency percentiles.
"""

import random

from locust import HttpUser, between, task

# The valid values of the data contract: the load test must send realistic requests,
# or it measures the speed of the 422 errors instead of the speed of the model.
CONTRACTS = ["month-to-month", "one-year", "two-year"]
PAYMENTS = ["card", "bank-transfer", "electronic-check"]
INTERNET = ["fiber", "dsl", "none"]


def random_customer() -> dict:
    """One customer that respects the contract, with a consistent total_charges."""
    tenure = random.randint(0, 72)
    monthly = round(random.uniform(20, 120), 2)
    return {
        "tenure_months": tenure,
        "monthly_charges": monthly,
        # A new customer (tenure 0) has no bill yet: null, as the CRM sends it.
        "total_charges": round(tenure * monthly, 2) if tenure else None,
        "contract": random.choice(CONTRACTS),
        "payment_method": random.choice(PAYMENTS),
        "internet_service": random.choice(INTERNET),
        "support_calls": random.randint(0, 8),
        "is_senior": random.randint(0, 1),
    }


class CrmUser(HttpUser):
    """A simulated CRM client. Locust runs one instance per simulated user."""

    # The think time between two requests of one user: with N users, the offered load
    # is about N / (0.3 s + latency) requests per second (Little's law).
    wait_time = between(0.1, 0.5)

    @task(10)  # weight 10: ten predictions for one health check
    def predict(self) -> None:
        batch = [random_customer() for _ in range(random.randint(1, 20))]
        self.client.post("/predict", json={"customers": batch})

    @task(1)
    def health(self) -> None:
        self.client.get("/health")
