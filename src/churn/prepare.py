from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import load_params
from churn.schema import RAW_SCHEMA


def clean(df):
    return df.drop_duplicates(subset="customer_id").reset_index(drop=True)


def split(df, test_size, seed):
    return train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["churn"],
    )


def main():
    params = load_params()
    raw = pd.read_csv(params["data"]["raw_path"])
    customers = RAW_SCHEMA.validate(clean(raw), lazy=True)
    train, test = split(customers, params["data"]["test_size"], params["seed"])

    output = Path(params["data"]["processed_dir"])
    output.mkdir(parents=True, exist_ok=True)
    train.to_csv(output / "train.csv", index=False)
    test.to_csv(output / "test.csv", index=False)

    print(f"prepare: {len(raw)} raw rows, train {len(train)}, test {len(test)}")


if __name__ == "__main__":
    main()
