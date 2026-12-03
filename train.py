"""Train, evaluate, and save all six California Housing regression models."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from prepare_data import prepare_data
from src.data_preprocessing import create_preprocessor, report_iqr_outliers
from src.evaluation import calculate_metrics


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
FIGURE_DIR = ROOT_DIR / "reports" / "figures"
REPORT_DIR = ROOT_DIR / "reports"
TARGET_COLUMN = "MedHouseVal"


def create_eda_figures(dataset):
    """Create and save the requested exploratory data analysis charts."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        palette="deep",
        rc={"axes.spines.top": False, "axes.spines.right": False},
    )

    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    sns.histplot(
        data=dataset,
        x=TARGET_COLUMN,
        bins=45,
        kde=True,
        color="#2563eb",
        alpha=0.75,
        line_kws={"linewidth": 2.5},
        ax=axis,
    )
    median_value = dataset[TARGET_COLUMN].median()
    axis.axvline(
        median_value,
        color="#dc2626",
        linestyle="--",
        linewidth=2,
        label=f"Median: ${median_value * 100000:,.0f}",
    )
    axis.set_title("Distribution of California District House Values", weight="bold", pad=14)
    axis.set_xlabel("Median house value (USD)")
    axis.set_ylabel("Number of districts")
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value * 100000:,.0f}"))
    axis.legend(frameon=False)
    figure.savefig(FIGURE_DIR / "house_price_distribution.png", dpi=180, bbox_inches="tight")
    plt.close()

    feature_data = dataset.drop(columns=[TARGET_COLUMN])
    figure, axes = plt.subplots(4, 2, figsize=(14, 15), constrained_layout=True)
    feature_colors = sns.color_palette("viridis", n_colors=len(feature_data.columns))
    for axis, (column, color) in zip(axes.flat, zip(feature_data.columns, feature_colors)):
        sns.histplot(
            data=feature_data,
            x=column,
            bins=35,
            color=color,
            kde=True,
            ax=axis,
        )
        axis.set_title(column, weight="bold")
        axis.set_ylabel("District count")
    figure.suptitle("California Housing Feature Distributions", weight="bold", fontsize=17)
    figure.savefig(FIGURE_DIR / "feature_distributions.png", dpi=180, bbox_inches="tight")
    plt.close()

    correlations = dataset.corr(numeric_only=True)
    upper_triangle = np.triu(np.ones_like(correlations, dtype=bool), k=1)
    figure, axis = plt.subplots(figsize=(11, 9), constrained_layout=True)
    sns.heatmap(
        correlations,
        mask=upper_triangle,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.8,
        cbar_kws={"shrink": 0.8, "label": "Pearson correlation"},
        ax=axis,
    )
    axis.set_title("Correlation Between Features and House Value", weight="bold", pad=16)
    figure.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close()

    sample = dataset.sample(min(4000, len(dataset)), random_state=42)
    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    sns.regplot(
        data=sample,
        x="MedInc",
        y=TARGET_COLUMN,
        scatter_kws={"alpha": 0.25, "s": 18, "color": "#0f766e"},
        line_kws={"color": "#dc2626", "linewidth": 2.5},
        ax=axis,
    )
    axis.set_title("House Value Rises with District Median Income", weight="bold", pad=14)
    axis.set_xlabel("Median income (tens of thousands of USD)")
    axis.set_ylabel("Median house value (USD)")
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value * 100000:,.0f}"))
    figure.savefig(FIGURE_DIR / "income_vs_house_value.png", dpi=180, bbox_inches="tight")
    plt.close()

    figure, axis = plt.subplots(figsize=(10, 7), constrained_layout=True)
    points = axis.scatter(
        sample["Longitude"],
        sample["Latitude"],
        c=sample[TARGET_COLUMN],
        cmap="viridis",
        s=12,
        alpha=0.65,
        linewidths=0,
    )
    axis.set_title("California Geography and District House Values", weight="bold", pad=14)
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    colorbar = figure.colorbar(points, ax=axis, shrink=0.85)
    colorbar.set_label("Median house value (USD)")
    colorbar.ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"${value * 100000:,.0f}")
    )
    figure.savefig(FIGURE_DIR / "california_geography.png", dpi=180, bbox_inches="tight")
    plt.close()

    outlier_summary = report_iqr_outliers(feature_data)
    print("\nIQR outlier counts (features only; no rows are removed):")
    print(outlier_summary.to_string(index=False))
    figure, axes = plt.subplots(4, 2, figsize=(14, 13), constrained_layout=True)
    for axis, column in zip(axes.flat, feature_data.columns):
        sns.boxplot(
            x=feature_data[column],
            ax=axis,
            color="#93c5fd",
            fliersize=2.5,
            linewidth=1.2,
        )
        axis.set_title(f"{column} (IQR outliers)", weight="bold")
        axis.set_xlabel("Feature value")
    figure.suptitle("Feature Outliers: Values Beyond the IQR Whiskers", weight="bold", fontsize=17)
    figure.savefig(FIGURE_DIR / "feature_outliers.png", dpi=180, bbox_inches="tight")
    plt.close()


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, dataset = prepare_data()
    create_eda_figures(dataset)

    # A linear kernel keeps Support Vector Regression manageable on this dataset.
    model_definitions = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=5),
        "Support Vector Regressor": SVR(kernel="linear", C=1.0, epsilon=0.1),
    }

    results = []
    for model_name, estimator in model_definitions.items():
        print(f"\nTraining {model_name}...")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", create_preprocessor(X_train.columns)),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = calculate_metrics(y_test, predictions)
        results.append({"model": model_name, **metrics})

        filename = model_name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(pipeline, MODEL_DIR / filename)
        print(
            f"Test R2: {metrics['r2_score']:.4f} | "
            f"MAE: {metrics['mae']:.4f} | RMSE: {metrics['rmse']:.4f}"
        )
        print(f"Saved pipeline: {MODEL_DIR / filename}")

    comparison = pd.DataFrame(results).sort_values("rmse").reset_index(drop=True)
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    chart_data = comparison.sort_values("rmse", ascending=True)
    bars = sns.barplot(
        data=chart_data,
        x="rmse",
        y="model",
        color="#4f86c6",
        ax=axis,
    )
    bars.patches[0].set_color("#0f766e")
    for bar, rmse in zip(bars.patches, chart_data["rmse"]):
        axis.text(
            rmse + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{rmse:.3f}",
            va="center",
            fontsize=10,
        )
    axis.set_title("Test-Set Model Comparison (Lower RMSE Is Better)", weight="bold", pad=14)
    axis.set_xlabel("Root Mean Squared Error (target units of $100,000)")
    axis.set_ylabel("")
    axis.set_xlim(0, chart_data["rmse"].max() * 1.18)
    figure.savefig(FIGURE_DIR / "model_rmse_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()

    best_model = comparison.iloc[0]
    print("\nModel comparison (sorted by test RMSE; target units are $100,000):")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest model by test RMSE: {best_model['model']}")
    print(f"Saved comparison to: {REPORT_DIR / 'model_comparison.csv'}")
    print(f"Saved EDA figures to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
