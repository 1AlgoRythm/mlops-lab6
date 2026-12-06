from pathlib import Path

import joblib

# Next to this file's folder, so the server works from any directory.
MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "iris_model.pkl"

def predict_data(X):
    """
    Predict the class labels for the input data.
    Args:
        X (numpy.ndarray): Input data for which predictions are to be made.
    Returns:
        y_pred (numpy.ndarray): Predicted class labels.
    """
    model = joblib.load(MODEL_PATH)
    y_pred = model.predict(X)
    return y_pred
