import json
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data import load_data, split_data

# Next to this file's folder, so the script works from any directory.
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "auto_mpg_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

def fit_model(X_train, y_train):
    """
    Train a Random Forest Regressor and save the model to a file.
    The origin column is text, so it is turned into one 0/1 column per origin first.
    The model and that step are saved together, so the server needs no separate encoder.
    Args:
        X_train (pandas.DataFrame): Training features.
        y_train (pandas.Series): Training target values.
    Returns:
        model (sklearn.pipeline.Pipeline): The fitted model.
    """
    encode_origin = ColumnTransformer(
        [("origin", OneHotEncoder(handle_unknown="ignore"), ["origin"])],
        remainder="passthrough",
    )
    model = Pipeline([
        ("encode", encode_origin),
        ("forest", RandomForestRegressor(n_estimators=100, random_state=12)),
    ])
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    return model

def score_model(model, X_train, y_train, X_test, y_test):
    """
    Score the model on the held-out cars and compare it with always guessing the training average.
    Returns:
        metrics (dict): Row counts, mean absolute error, the guess-the-average error, and R squared.
    """
    predictions = model.predict(X_test)
    guess = float(y_train.mean())
    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "mae": round(float(mean_absolute_error(y_test, predictions)), 3),
        "mae_guessing_the_average": round(float(mean_absolute_error(y_test, [guess] * len(y_test))), 3),
        "r2": round(float(r2_score(y_test, predictions)), 3),
    }

if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = fit_model(X_train, y_train)
    metrics = score_model(model, X_train, y_train, X_test, y_test)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)
