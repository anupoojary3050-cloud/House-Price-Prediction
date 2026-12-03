# House Price Predictor Using Machine Learning

A beginner-friendly data science mini project that uses the California Housing
dataset from Scikit-learn to estimate district-level median house values. It
creates exploratory charts, trains and compares six regression models, saves
the complete preprocessing/model pipelines, and provides an interactive
Streamlit application.

> **Important:** This predicts a California district's median house value, not
> the sale price of a specific home. The dataset target, `MedHouseVal`, is in
> units of **$100,000**. The app multiplies predictions by 100,000 to display
> US dollars.

## Objectives

- Download and inspect a real dataset.
- Explore its features, target, correlations, and outliers.
- Build a leakage-safe machine-learning workflow.
- Evaluate six regressors on a held-out test set.
- Save trained models and present results in an interactive app.

## Dataset description

Scikit-learn's California Housing dataset contains 20,640 records describing
California census block groups from the 1990 census. The eight numeric input
features are:

| Feature | Meaning |
| --- | --- |
| `MedInc` | Median income in tens of thousands of US dollars |
| `HouseAge` | Median house age in years |
| `AveRooms` | Average rooms per household |
| `AveBedrms` | Average bedrooms per household |
| `Population` | Block-group population |
| `AveOccup` | Average household occupancy |
| `Latitude` | Latitude |
| `Longitude` | Longitude |

`MedHouseVal` is the target, measured in hundreds of thousands of dollars.
There is **no construction-year feature** in this dataset. The dataset is
downloaded through Scikit-learn and saved locally as `data/raw/housing.csv`.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit, and Joblib.

## Methodology

1. `prepare_data.py` fetches the dataset, writes the raw CSV, prints dataset
   information and quality checks, and creates a reproducible 80/20 split.
2. `train.py` creates polished Seaborn/Matplotlib charts: target and feature
   distributions, a lower-triangle correlation heatmap, income and geographic
   scatterplots, per-feature outlier boxplots, and a test RMSE comparison.
   IQR outliers are counted and visualized, not automatically removed:
   extreme values can be real districts.
3. Data is split before preprocessing. Each model is a Scikit-learn pipeline
   that learns median imputation and standard scaling from training data only.
   All features are numeric, so categorical encoding is not applicable.
4. Each model is evaluated on the same held-out test set. Metrics are saved to
   `reports/model_comparison.csv` and each fitted pipeline is saved in `models/`.
5. `app.py` uses the saved files to show all six predictions, data charts, and
   the test-set model comparison. Its dashboard includes selectable Ocean,
   Forest, Sunset, Midnight, Aurora, Lavender, and Coral themes, responsive
   chart layouts, animated color accents, and subtle 3D hover effects.

## Machine learning algorithms

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- K-Nearest Neighbors Regressor
- Support Vector Regressor (linear kernel for practical training time)

## Model evaluation and results

The test metrics are:

- **R2 score:** proportion of target variation explained by the model (higher is better).
- **MAE:** average absolute error.
- **RMSE:** square root of the average squared error; the best model is the one
  with the lowest test RMSE.

MAE and RMSE in `model_comparison.csv` use the dataset's $100,000 target units.
Multiply them by 100,000 to express errors in dollars. Results are generated
when you train the project; no model scores are hard-coded or invented. The
best model is printed by `train.py` and highlighted by the app.

Results from the training run completed for this project (80/20 split,
`random_state=42`):

| Model | R2 | MAE (target units) | RMSE (target units) |
| --- | ---: | ---: | ---: |
| Random Forest Regressor | 0.8048 | 0.3274 | 0.5058 |
| Gradient Boosting Regressor | 0.7756 | 0.3717 | 0.5422 |
| KNN Regressor | 0.6700 | 0.4462 | 0.6576 |
| Decision Tree Regressor | 0.6146 | 0.4562 | 0.7106 |
| Linear Regression | 0.5758 | 0.5332 | 0.7456 |
| Support Vector Regressor | 0.5579 | 0.5120 | 0.7611 |

Random Forest had the lowest measured test RMSE in this run: 0.5058 target
units, or about **$50,581**. The errors are dataset-dependent and can vary if
the dataset or library versions change; use your own generated CSV as the
source of truth after retraining.

## Run the project

See [RUN_GUIDE.txt](RUN_GUIDE.txt) for step-by-step Windows setup and commands.
The short version, from this project folder, is:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

The first data download requires an internet connection.

## Project structure

```text
House-Price-Predictor/
├── app.py
├── train.py
├── prepare_data.py
├── requirements.txt
├── README.md
├── RUN_GUIDE.txt
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   ├── figures/
│   └── model_comparison.csv
└── src/
    ├── __init__.py
    ├── data_preprocessing.py
    ├── evaluation.py
    └── prediction.py
```

Generated CSVs, model binaries, and figures appear after running the scripts.

## Future enhancements

- Add cross-validation and systematic hyperparameter tuning.
- Compare additional algorithms and explain model behavior with feature importance.
- Add input validation and uncertainty ranges.
- Deploy the Streamlit app and add automated tests.
- Explore updated housing data while clearly documenting its limitations.
