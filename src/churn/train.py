from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn.config import load_params
from churn.features import build_pipeline, split_xy

MODEL_DIR = Path("models")


def train_model(train, params):
    X, y = split_xy(train)
    pipeline = build_pipeline(params["train"], params["seed"])

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=params["seed"])
    cv_auc = cross_val_score(pipeline, X, y, cv=folds, scoring="roc_auc").mean()

    pipeline.fit(X, y)
    return pipeline, float(cv_auc)


def main():
    params = load_params()
    processed_dir = Path(params["data"]["processed_dir"])
    train = pd.read_csv(processed_dir / "train.csv")

    pipeline, cv_auc = train_model(train, params)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "model.joblib")
    print(f"train: {params['train']['model']} cv_roc_auc={cv_auc:.4f}")


if __name__ == "__main__":
    main()
