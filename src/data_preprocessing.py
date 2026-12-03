"""Data preparation helpers and leakage-safe preprocessing pipelines."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def report_iqr_outliers(data: pd.DataFrame) -> pd.DataFrame:
    """Return IQR-based outlier counts for numeric columns without deleting rows."""
    numeric_data = data.select_dtypes(include="number")
    rows = []
    for column in numeric_data.columns:
        values = numeric_data[column].dropna()
        if values.empty:
            rows.append({"feature": column, "lower_bound": None, "upper_bound": None, "outlier_count": 0})
            continue
        first_quartile = values.quantile(0.25)
        third_quartile = values.quantile(0.75)
        iqr = third_quartile - first_quartile
        lower_bound = first_quartile - 1.5 * iqr
        upper_bound = third_quartile + 1.5 * iqr
        outlier_count = ((values < lower_bound) | (values > upper_bound)).sum()
        rows.append(
            {
                "feature": column,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "outlier_count": int(outlier_count),
            }
        )
    return pd.DataFrame(rows)


def create_preprocessor(feature_names):
    """Create a numeric imputation-and-scaling pipeline for model features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, list(feature_names))],
        remainder="drop",
    )
