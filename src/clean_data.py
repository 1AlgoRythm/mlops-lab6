"""Clean the UCI Auto MPG file.

Reads  data/raw/auto_mpg_uci.csv  (as downloaded, untouched)
Writes data/auto_mpg_clean.csv    (what the model trains on)

Run from the repo root:  python src/clean_data.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "auto_mpg_uci.csv"
CLEAN = ROOT / "data" / "auto_mpg_clean.csv"

# Spelling slips and short forms that are plainly the same make.
MAKE_FIXES = {
    "chevroelt": "chevrolet",
    "chevy": "chevrolet",
    "maxda": "mazda",
    "toyouta": "toyota",
    "vokswagen": "volkswagen",
    "vw": "volkswagen",
    "mercedes": "mercedes-benz",
}

# The UCI file does not define the origin codes. These labels were checked
# against the makes under each code: 1 holds Ford, Chevrolet and similar;
# 2 holds Volkswagen, Peugeot, Fiat; 3 holds Toyota, Datsun, Honda.
ORIGIN = {1: "usa", 2: "europe", 3: "japan"}


def main() -> None:
    df = pd.read_csv(RAW)
    report = [f"raw rows: {len(df)}"]

    # 1. The raw file wrote car names with commas where spaces belong.
    df["car_name"] = df["car_name"].str.replace(",", " ", regex=False)

    # 2. A separate, tidied make column (the first word of the name).
    make = df["car_name"].str.split(" ").str[0]
    fixed = make.isin(MAKE_FIXES)
    report.append(f"make spellings fixed: {int(fixed.sum())} rows")
    df["make"] = make.replace(MAKE_FIXES)

    # 3. Origin codes become words.
    df["origin"] = df["origin"].map(ORIGIN)
    assert df["origin"].notna().all(), "unknown origin code"

    # 4. Model year is two digits (70 to 82). Make it a real year.
    df["model_year"] = df["model_year"] + 1900

    # 5. Six rows have no horsepower. Drop them rather than invent a value.
    missing = df["horsepower"].isna()
    report.append(f"rows dropped for missing horsepower: {int(missing.sum())}")
    df = df[~missing].reset_index(drop=True)

    # 6. Target first, then the features, then the labels for people.
    df = df[["mpg", "cylinders", "displacement", "horsepower", "weight",
             "acceleration", "model_year", "origin", "make", "car_name"]]

    # Checks that must hold before the file is written.
    assert not df.isna().any().any(), "missing values left"
    assert not df.duplicated().any(), "duplicate rows"
    assert df["mpg"].between(5, 60).all(), "mpg out of range"

    df.to_csv(CLEAN, index=False)
    report.append(f"clean rows: {len(df)}  columns: {list(df.columns)}")
    print("\n".join(report))


if __name__ == "__main__":
    sys.exit(main())
