
"""
MarketMind - Model Dataset Validation
"""

from pathlib import Path
import pandas as pd
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR
    / "data"
    / "features"
    / "nse_equities_model_ready.csv"
)


def main():

    df = pd.read_csv(DATA_PATH)

    df["Date"] = pd.to_datetime(df["Date"])

    print("\n========== MODEL DATASET VALIDATION ==========")

    print("\nDataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isna().sum().sum())

    print("\nDuplicate records:")
    print(df.duplicated(["Ticker", "Date"]).sum())

    print("\nDate range per ticker:")

    print(
        df.groupby("Ticker")["Date"]
        .agg(["min", "max", "count"])
    )

    print("\nTarget distribution:")

    print(
        df.groupby("Ticker")["Target_Next_Day_Return"]
        .agg(["mean", "std", "min", "max"])
    )

    print("\nTarget percentiles:")

    print(
        df["Target_Next_Day_Return"]
        .quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    )

    # Check that each ticker is chronologically sorted
    for ticker, group in df.groupby("Ticker"):

        assert group["Date"].is_monotonic_increasing, (
            f"Date order incorrect for {ticker}"
        )

    # Check target values are finite
    assert np.isfinite(
        df["Target_Next_Day_Return"]
    ).all()

    print("\nAll basic validation checks passed.")


if __name__ == "__main__":
    main()
