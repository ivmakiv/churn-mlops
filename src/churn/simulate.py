"""Send simulated production traffic to the API.

    python -m churn.simulate --n 600 --drift 0.0              # normal week
    python -m churn.simulate --n 600 --drift 1.0 --seed 8     # after the price increase

The true labels are not sent (in real life they arrive weeks later); they are saved to
data/production/labeled_<seed>.csv to evaluate the model once "the future" is known.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from churn.data import generate_customers
from churn.features import FEATURES


# A tiny HTTP client from the standard library: the simulator needs no extra package.
def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    # timeout: never wait forever for an API that hangs.
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")  # where the API listens
    parser.add_argument("--n", type=int, default=600)  # customers to send
    parser.add_argument("--batch", type=int, default=50)  # customers per request
    parser.add_argument("--drift", type=float, default=0.0)  # 0: normal week, 1: price increase
    parser.add_argument("--seed", type=int, default=7)  # a different seed, a different week
    args = parser.parse_args()

    df = generate_customers(args.n, seed=args.seed, drift=args.drift, duplicates=False)
    # The labels are not sent to the API (in real life they arrive weeks later); they are
    # stored to evaluate the model once "the future" is known.
    out = Path("data/production")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"labeled_{args.seed}.csv", index=False)

    # Count the customers the API flags as churners, batch by batch.
    flagged = 0
    for start in range(0, len(df), args.batch):
        # Send only what the CRM would send: the id and the features, never the label.
        chunk = df.iloc[start : start + args.batch][["customer_id", *FEATURES]]
        # A missing total_charges must be sent as JSON null: NaN is not valid JSON.
        records = chunk.astype(object).where(chunk.notna(), None).to_dict("records")
        response = post(f"{args.url}/predict", {"customers": records})
        flagged += sum(p["churn"] for p in response["predictions"])
    print(
        f"sent {len(df)} customers (drift={args.drift}); predicted churners: {flagged} "
        f"({flagged / len(df):.1%}); actual churn rate {df['churn'].mean():.1%}"
    )


if __name__ == "__main__":
    main()
