"""Helpers used by the Streamlit prediction application."""

import joblib
import pandas as pd


def predict_with_all_models(input_values, model_directory, model_names):
    """Load each saved pipeline and return predictions in dataset target units."""
    input_frame = pd.DataFrame([input_values])
    predictions = {}
    for model_name in model_names:
        model_path = model_directory / f"{model_name}.joblib"
        model = joblib.load(model_path)
        predictions[model_name] = float(model.predict(input_frame)[0])
    return predictions
