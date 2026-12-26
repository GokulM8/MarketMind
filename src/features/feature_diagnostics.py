
"""
MarketMind - Feature Diagnostics

Analyses missing values in engineered features
and prepares a model-ready dataset.
"""

from pathlib import Path

import pandas as pd


# --------------------------------
# 1. Configuration
# --------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT_DIR
    / "data"
    / "features"
    / "nse_equities_features.csv"
)

OUTPUT_DIR = ROOT_DIR / "data" / "features"

OUTPUT_PATH = (
    OUTPUT_DIR
    / "nse_equities_model_ready.csv"
)


# --------------------------------
# 2. Load Features
# --------------------------------

def load_features():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    df["Date"] = pd.to_datetime(df["Date"])

    return df


# --------------------------------
# 3. Missing Value Analysis
# --------------------------------

def analyse_missing_values(df):

    print("\n========== MISSING VALUE ANALYSIS ==========")

    missing = df.isna().sum()

    missing = missing[missing > 0].sort_values(
        ascending=False
    )

    missing_percentage = (
        df.isna().mean() * 100
    )

    report = pd.DataFrame({
        "Missing_Count": missing,
        "Missing_Percentage": missing_percentage.loc[
            missing.index
        ],
    })

    print(report)

    print("\nMissing values by ticker:")

    print(
        df.groupby("Ticker")
        .apply(
            lambda group: group.isna().sum(),
            include_groups=False,
        )
    )

    return report


# --------------------------------
# 4. Prepare Model-Ready Dataset
# --------------------------------

def prepare_model_dataset(df):

    # Columns that should be available for modelling.
    feature_columns = [
        "Return_Lag_1D",
        "Return_Lag_2D",
        "Return_Lag_3D",
        "Return_Lag_5D",
        "Return_Lag_10D",
        "SMA_5_Ratio",
        "SMA_10_Ratio",
        "SMA_20_Ratio",
        "SMA_50_Ratio",
        "EMA_12_Ratio",
        "EMA_26_Ratio",
        "RSI_14",
        "MACD",
        "MACD_Signal",
        "MACD_Histogram",
        "Volatility_5D",
        "Volatility_10D",
        "Volatility_20D",
        "Volume_Change",
        "Volume_Ratio_20D",
        "Intraday_Range_Pct",
    ]

    target_column = "Target_Next_Day_Return"

    required_columns = (
        ["Date", "Ticker", "Company"]
        + feature_columns
        + [target_column]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    model_df = df[required_columns].copy()

    original_rows = len(model_df)

    # Remove rows where selected features or target are unavailable.
    model_df = model_df.dropna(
        subset=feature_columns + [target_column]
    )

    model_df = model_df.replace(
        [float("inf"), float("-inf")],
        pd.NA,
    )

    model_df = model_df.dropna(
        subset=feature_columns + [target_column]
    )

    model_df = model_df.sort_values(
        ["Ticker", "Date"]
    ).reset_index(drop=True)

    removed_rows = original_rows - len(model_df)

    print("\n========== MODEL DATASET SUMMARY ==========")

    print("Original rows:", original_rows)
    print("Model-ready rows:", len(model_df))
    print("Removed rows:", removed_rows)

    print("\nRecords per ticker:")

    print(model_df["Ticker"].value_counts())

    print("\nRemaining missing values:")

    print(model_df.isna().sum().sum())

    return model_df


# --------------------------------
# 5. Save Model-Ready Dataset
# --------------------------------

def save_dataset(df):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nModel-ready dataset saved:")
    print(OUTPUT_PATH)


# --------------------------------
# 6. Main
# --------------------------------

def main():

    df = load_features()

    analyse_missing_values(df)

    model_df = prepare_model_dataset(df)

    save_dataset(model_df)

    print("\nFeature diagnostics completed.")


if __name__ == "__main__":
    main()
