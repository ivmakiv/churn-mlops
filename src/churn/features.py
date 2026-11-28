import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "churn"
ID_COLUMN = "customer_id"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_calls",
]
CATEGORICAL_FEATURES = ["contract", "payment_method", "internet_service"]
BINARY_FEATURES = ["is_senior"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES


class RatioFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        estimate = X["tenure_months"] * X["monthly_charges"]
        X["total_charges"] = X["total_charges"].astype(float).fillna(estimate)

        tenure = X["tenure_months"].clip(lower=1)
        X["avg_monthly_spend"] = X["total_charges"] / tenure
        X["calls_per_year"] = X["support_calls"] / (tenure / 12)
        return X

def build_preprocessor():
    numeric = NUMERIC_FEATURES + ["avg_monthly_spend", "calls_per_year"]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
        ]
    )


def build_model(train_params, seed):
    name = train_params["model"]
    settings = train_params.get(name, {})

    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **settings)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=seed, **settings)

    raise ValueError(f"Unknown model: {name!r}")


def build_pipeline(train_params, seed):
    return Pipeline(
        [
            ("ratios", RatioFeatures()),
            ("preprocess", build_preprocessor()),
            ("model", build_model(train_params, seed)),
        ]
    )


def split_xy(df):
    return df[FEATURES], df[TARGET].to_numpy()