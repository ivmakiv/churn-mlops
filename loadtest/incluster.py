"""Load generator that runs INSIDE the cluster and calls the Service, like real clients.

    kubectl create configmap load --from-file=loadtest/incluster.py
    kubectl apply -f k8s/loadtest-pod.yaml          # 240 s, 12 threads per pod
    kubectl logs -f loadtest

Why not "kubectl port-forward" + Locust? port-forward attaches to ONE pod: it breaks when a
rolling update removes that pod, and it sends all the load to that pod, so neither the
rolling update nor the autoscaler can be observed correctly through it.
"""

import json
import random
import sys
import threading
import time
import urllib.request

URL = "http://churn-api/predict"  # the Service name, resolved by the cluster DNS


# One random but VALID customer (the data contract of the API).
def customer() -> dict:
    tenure = random.randint(1, 72)
    monthly = round(random.uniform(20, 120), 2)
    return {
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": round(tenure * monthly, 2),
        "contract": random.choice(["month-to-month", "one-year", "two-year"]),
        "payment_method": random.choice(["card", "bank-transfer", "electronic-check"]),
        "internet_service": random.choice(["fiber", "dsl", "none"]),
        "support_calls": random.randint(0, 8),
        "is_senior": random.randint(0, 1),
    }


def main() -> None:
    duration, threads = float(sys.argv[1]), int(sys.argv[2])  # from the command of the pod: 240 12
    end = time.time() + duration
    # Counters shared by every thread.
    stats = {"ok": 0, "failed": 0}
    versions: dict[str, int] = {}  # answers per model version: shows the rollout
    lock = threading.Lock()  # one thread at a time updates the counters

    # Each thread sends batches of 20 customers, back to back, until the end time.
    def worker() -> None:
        while time.time() < end:
            body = json.dumps({"customers": [customer() for _ in range(20)]}).encode()
            request = urllib.request.Request(
                URL, data=body, headers={"Content-Type": "application/json"}
            )
            try:
                answer = json.loads(urllib.request.urlopen(request, timeout=10).read())
                with lock:
                    stats["ok"] += 1
                    v = answer["model_version"]
                    versions[v] = versions.get(v, 0) + 1
            except Exception:  # any error counts: timeouts, refused connections, 5xx
                with lock:
                    stats["failed"] += 1

    # Start every thread, then wait for all of them to finish.
    pool = [threading.Thread(target=worker) for _ in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    # Read with "kubectl logs loadtest": failed=0 during a rolling update is the goal.
    print(f"requests ok={stats['ok']} failed={stats['failed']} by model version={versions}")


if __name__ == "__main__":
    main()
