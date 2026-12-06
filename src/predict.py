import json
from pathlib import Path

import joblib
import pandas as pd

from data import FEATURES

# Next to this file's folder, so the server works from any directory.
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "auto_mpg_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

def load_model():
    """
    Read the saved model from disk. The server calls this once, when it starts.
    Returns:
        model (sklearn.pipeline.Pipeline): The fitted model.
    """
    return joblib.load(MODEL_PATH)

def load_metrics():
    """
    Read the scores that train.py wrote next to the model.
    Returns:
        metrics (dict): Row counts, mean absolute error, the guess-the-average error and R squared.
    """
    return json.loads(METRICS_PATH.read_text())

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
