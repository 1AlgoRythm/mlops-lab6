from pathlib import Path

import joblib
import pandas as pd

from data import FEATURES

# Next to this file's folder, so the server works from any directory.
MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "auto_mpg_model.joblib"

def predict_data(rows):
    """
    Predict miles per gallon for the input cars.
    Args:
        rows (list[dict]): One dict per car, with the seven feature names as keys.
    Returns:
        y_pred (numpy.ndarray): Predicted miles per gallon, one per car.
    """
    model = joblib.load(MODEL_PATH)
    X = pd.DataFrame(rows, columns=FEATURES)
    y_pred = model.predict(X)
    return y_pred
