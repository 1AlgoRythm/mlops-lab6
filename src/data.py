from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Next to this file's folder, so the code works from any directory.
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "auto_mpg_clean.csv"

# The columns the model learns from, in this order. make and car_name are for people to read.
FEATURES = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin"]
TARGET = "mpg"

def load_data():
    """
    Load the cleaned Auto MPG data and return the features and target values.
    Returns:
        X (pandas.DataFrame): The seven feature columns, one row per car.
        y (pandas.Series): Miles per gallon for each car.
    """
    df = pd.read_csv(DATA_PATH)
    return df[FEATURES], df[TARGET]

def split_data(X, y):
    """
    Split the data into training and testing sets.
    Args:
        X (pandas.DataFrame): The features of the dataset.
        y (pandas.Series): The target values of the dataset.
    Returns:
        X_train, X_test, y_train, y_test (tuple): The split dataset.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=12)
    return X_train, X_test, y_train, y_test
