from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from churn.config import load_params
from churn.features import build_pipeline, split_xy


def main():
    params = load_params()
    processed = Path(params["data"]["processed_dir"])

    X_train, y_train = split_xy(pd.read_csv(processed / "train.csv"))
    X_test, y_test = split_xy(pd.read_csv(processed / "test.csv"))

    pipeline = build_pipeline(params["train"], params["seed"])
    pipeline.fit(X_train, y_train)

    churn_probability = pipeline.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, churn_probability)
    accuracy = accuracy_score(y_test, churn_probability >= 0.5)
    baseline = 1 - y_test.mean()

    Path("models").mkdir(exist_ok=True)
    joblib.dump(pipeline, "models/model.joblib")

    print(f"train: roc_auc={roc_auc:.4f} accuracy={accuracy:.4f} (baseline {baseline:.4f})")


if __name__ == "__main__":
    main()
