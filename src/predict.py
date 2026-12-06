from pathlib import Path

import joblib
import pandas as pd

from data import FEATURES

# Next to this file's folder, so the server works from any directory.
MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "auto_mpg_model.joblib"

def load_model():
    """
    Read the saved model from disk. The server calls this once, when it starts.
    Returns:
        model (sklearn.pipeline.Pipeline): The fitted model.
    """
    return joblib.load(MODEL_PATH)

def predict_data(model, rows):
    """
    Predict miles per gallon for the input cars.
    Args:
        model (sklearn.pipeline.Pipeline): The model from load_model().
        rows (list[dict]): One dict per car, with the seven feature names as keys.
    Returns:
        y_pred (numpy.ndarray): Predicted miles per gallon, one per car.
    """
    X = pd.DataFrame(rows, columns=FEATURES)
    y_pred = model.predict(X)
    return y_pred
