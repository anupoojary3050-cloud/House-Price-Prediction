"""Download the California Housing data and create reproducible data splits."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TARGET_COLUMN = "MedHouseVal"


def prepare_data():
    """Fetch the dataset, save it, print diagnostics, and write train/test CSVs."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading/loading the California Housing dataset...")
    housing = fetch_california_housing(as_frame=True)
    dataset = housing.frame.copy()
    dataset.to_csv(RAW_DIR / "housing.csv", index=False)

    print("\nDataset information:")
    print(f"Rows: {len(dataset):,}")
    print(f"Columns: {len(dataset.columns)}")
    print("\nColumn types and non-null counts:")
    dataset.info()
    print("\nMissing values by column:")
    print(dataset.isnull().sum())
    print(f"\nDuplicate rows: {dataset.duplicated().sum():,}")
    print(
        "\nTarget note: MedHouseVal is measured in hundreds of thousands "
        "of US dollars (multiply by 100,000 for dollars)."
    )

    features = dataset.drop(columns=[TARGET_COLUMN])
    target = dataset[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )

    train_data = X_train.copy()
    train_data[TARGET_COLUMN] = y_train
    test_data = X_test.copy()
    test_data[TARGET_COLUMN] = y_test
    train_data.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_data.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print(f"\nSaved raw dataset to: {RAW_DIR / 'housing.csv'}")
    print(f"Saved {len(train_data):,} training rows and {len(test_data):,} test rows.")
    return X_train, X_test, y_train, y_test, dataset


if __name__ == "__main__":
    prepare_data()
