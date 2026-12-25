"""
MarketMind - Data Preprocessing

Initial dataset validation and inspection utilities.
"""

from pathlib import Path
import pandas as pd

from src.data.loader import REQUIRED_COLUMNS

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR 
    / "data" 
    / "processed" 
    / "nse_equities_5y_daily.csv"
) 

def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please run the data acquisition script first.")
    data = pd.read_csv(DATA_PATH,
                       parse_dates=["Date"]
                       )
    return data

def inspect_dataset(data: pd.DataFrame):
    print("\n========== DATASET OVERVIEW ==========")

    print("\nShape:")
    print(data.shape)

    print("\nColumns:")
    print(data.columns.tolist())

    print("\nData types:")
    print(data.dtypes)

    print("\nFirst five rows:")
    print(data.head())

    print("\nMissing values:")
    print(data.isnull().sum())

    print("\nDuplicate rows:")
    print(data.duplicated(
        subset=["Ticker", "Date"]
    ).sum())

    print("\nAsset distribution:")
    print(data["Ticker"].value_counts())

    print("\nDate coverage:")
    print(
        data.groupby("Ticker")["Date"]
        .agg(["min", "max", "count"])
    )

def validate_dataset(data: pd.DataFrame):
    # Check for required columns
    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Check for duplicates
    if data.duplicated(subset=["Ticker", "Date"]).any():
        raise ValueError("Duplicate rows found in the dataset.")

    # Check for missing values
    if data.isnull().any().any():
        raise ValueError("Missing values found in the dataset.")

    print("Dataset validation passed.")

if __name__ == "__main__":
    dataset = load_dataset()
    inspect_dataset(dataset)
    validate_dataset(dataset)