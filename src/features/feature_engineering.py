
"""
MarketMind - Feature Engineering Pipeline

Creates technical and statistical features from historical
NSE equity data for next-day return prediction.

All features are calculated independently for each ticker.
"""

from pathlib import Path
import logging

import numpy as np
import pandas as pd


# --------------------------------
# 1. Configuration
# --------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "nse_equities_5y_daily.csv"
)

FEATURE_DIR = ROOT_DIR / "data" / "features"

OUTPUT_CSV = FEATURE_DIR / "nse_equities_features.csv"
OUTPUT_PARQUET = FEATURE_DIR / "nse_equities_features.parquet"

LAG_PERIODS = [1, 2, 3, 5, 10]

SMA_PERIODS = [5, 10, 20, 50]

EMA_PERIODS = [12, 26]

VOLATILITY_PERIODS = [5, 10, 20]

TRADING_DAYS = 252


# --------------------------------
# 2. Logging
# --------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------
# 3. Load Historical Data
# --------------------------------

def load_data() -> pd.DataFrame:

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "Date",
        "Ticker",
        "Company",
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values(
        ["Ticker", "Date"]
    ).reset_index(drop=True)

    if df.duplicated(["Ticker", "Date"]).any():
        raise ValueError(
            "Duplicate ticker-date records found."
        )

    logger.info("Loaded dataset: %s", df.shape)

    return df


# --------------------------------
# 4. Calculate Daily Returns
# --------------------------------

def add_return_features(group: pd.DataFrame) -> pd.DataFrame:

    group = group.copy()

    group["Daily_Return"] = (
        group["Adj Close"].pct_change(fill_method=None)
    )

    for lag in LAG_PERIODS:

        group[f"Return_Lag_{lag}D"] = (
            group["Daily_Return"].shift(lag)
        )

    return group


# --------------------------------
# 5. Moving Average Features
# --------------------------------

def add_moving_average_features(
    group: pd.DataFrame,
) -> pd.DataFrame:

    group = group.copy()

    price = group["Adj Close"]

    for period in SMA_PERIODS:

        sma = price.rolling(
            window=period,
            min_periods=period,
        ).mean()

        group[f"SMA_{period}"] = sma

        # Relative distance from the moving average.
        group[f"SMA_{period}_Ratio"] = (
            price / sma
        ) - 1

    for period in EMA_PERIODS:

        ema = price.ewm(
            span=period,
            adjust=False,
            min_periods=period,
        ).mean()

        group[f"EMA_{period}"] = ema

        group[f"EMA_{period}_Ratio"] = (
            price / ema
        ) - 1

    return group


# --------------------------------
# 6. RSI Feature
# --------------------------------

def add_rsi_feature(
    group: pd.DataFrame,
    period: int = 14,
) -> pd.DataFrame:

    group = group.copy()

    delta = group["Adj Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder's smoothed moving averages
    average_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    average_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    relative_strength = (
        average_gain / average_loss.replace(0, np.nan)
    )

    rsi = 100 - (
        100 / (1 + relative_strength)
    )

    # Handle a period with gains but no losses.
    rsi = rsi.mask(
        (average_loss == 0) & (average_gain > 0),
        100,
    )

    # Handle a period with neither gains nor losses.
    rsi = rsi.mask(
        (average_loss == 0) & (average_gain == 0),
        50,
    )

    group["RSI_14"] = rsi

    return group


# --------------------------------
# 7. MACD Features
# --------------------------------

def add_macd_features(
    group: pd.DataFrame,
) -> pd.DataFrame:

    group = group.copy()

    price = group["Adj Close"]

    ema_12 = price.ewm(
        span=12,
        adjust=False,
        min_periods=12,
    ).mean()

    ema_26 = price.ewm(
        span=26,
        adjust=False,
        min_periods=26,
    ).mean()

    group["MACD"] = ema_12 - ema_26

    group["MACD_Signal"] = group["MACD"].ewm(
        span=9,
        adjust=False,
        min_periods=9,
    ).mean()

    group["MACD_Histogram"] = (
        group["MACD"] - group["MACD_Signal"]
    )

    return group


# --------------------------------
# 8. Volatility Features
# --------------------------------

def add_volatility_features(
    group: pd.DataFrame,
) -> pd.DataFrame:

    group = group.copy()

    returns = group["Daily_Return"]

    for period in VOLATILITY_PERIODS:

        rolling_std = returns.rolling(
            window=period,
            min_periods=period,
        ).std()

        group[f"Volatility_{period}D"] = rolling_std

        group[f"Annualized_Volatility_{period}D"] = (
            rolling_std * np.sqrt(TRADING_DAYS)
        )

    return group


# --------------------------------
# 9. Volume Features
# --------------------------------

def add_volume_features(
    group: pd.DataFrame,
) -> pd.DataFrame:

    group = group.copy()

    group["Volume_Change"] = (
        group["Volume"].pct_change(fill_method=None)
    )

    volume_average = group["Volume"].rolling(
        window=20,
        min_periods=20,
    ).mean()

    group["Volume_MA_20"] = volume_average

    group["Volume_Ratio_20D"] = (
        group["Volume"] / volume_average
    )

    return group


# --------------------------------
# 10. Price Range Features
# --------------------------------

def add_price_range_features(
    group: pd.DataFrame,
) -> pd.DataFrame:

    group = group.copy()

    # Intraday range relative to closing price.
    # Uses the unadjusted OHLC fields supplied by Yahoo Finance.
    group["Intraday_Range_Pct"] = (
        (group["High"] - group["Low"])
        / group["Close"].replace(0, np.nan)
    ) * 100

    return group


# --------------------------------
# 11. Target Construction
# --------------------------------

def add_target(group: pd.DataFrame) -> pd.DataFrame:

    group = group.copy()

    # Next trading day's adjusted close-to-close return.
    group["Target_Next_Day_Return"] = (
        group["Adj Close"].shift(-1)
        / group["Adj Close"]
    ) - 1

    return group


# --------------------------------
# 12. Process Each Ticker
# --------------------------------

def engineer_ticker_features(
    group: pd.DataFrame,
) -> pd.DataFrame:

    group = group.sort_values("Date").copy()

    group = add_return_features(group)

    group = add_moving_average_features(group)

    group = add_rsi_feature(group)

    group = add_macd_features(group)

    group = add_volatility_features(group)

    group = add_volume_features(group)

    group = add_price_range_features(group)

    group = add_target(group)

    return group


# --------------------------------
# 13. Build Complete Feature Dataset
# --------------------------------

def build_feature_dataset(
    df: pd.DataFrame,
) -> pd.DataFrame:

    logger.info("Starting feature engineering...")

    processed_groups = []

    for ticker, group in df.groupby(
        "Ticker",
        sort=False,
    ):

        logger.info(
            "Engineering features for %s",
            ticker,
        )

        processed = engineer_ticker_features(group)

        processed_groups.append(processed)

    features = pd.concat(
        processed_groups,
        ignore_index=True,
    )

    features = features.sort_values(
        ["Ticker", "Date"]
    ).reset_index(drop=True)

    # Replace infinite values from percentage calculations.
    features = features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return features


# --------------------------------
# 14. Validate Feature Dataset
# --------------------------------

def validate_features(
    features: pd.DataFrame,
) -> None:

    logger.info("Validating engineered features...")

    if features.empty:
        raise ValueError("Feature dataset is empty.")

    if features.duplicated(["Ticker", "Date"]).any():
        raise ValueError(
            "Duplicate ticker-date records found."
        )

    if "Target_Next_Day_Return" not in features.columns:
        raise ValueError("Target column was not generated.")

    # Verify target alignment independently for every ticker.
    expected_target = (
        features.groupby("Ticker")["Adj Close"].shift(-1)
        / features["Adj Close"]
    ) - 1

    valid = features["Target_Next_Day_Return"].notna()

    if not np.allclose(
        features.loc[valid, "Target_Next_Day_Return"],
        expected_target.loc[valid],
        equal_nan=True,
    ):
        raise ValueError("Target alignment validation failed.")

    # A next-day target should be missing on each ticker's
    # final observation only.
    missing_target_count = (
        features["Target_Next_Day_Return"].isna().sum()
    )

    expected_missing_targets = features["Ticker"].nunique()

    if missing_target_count != expected_missing_targets:
        raise ValueError(
            "Unexpected number of missing target values: "
            f"{missing_target_count}"
        )

    logger.info(
        "Validation passed. Rows: %d, columns: %d",
        len(features),
        len(features.columns),
    )


# --------------------------------
# 15. Save Feature Dataset
# --------------------------------

def save_features(features: pd.DataFrame) -> None:

    FEATURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    features.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    features.to_parquet(
        OUTPUT_PARQUET,
        index=False,
    )

    logger.info("CSV saved: %s", OUTPUT_CSV)
    logger.info("Parquet saved: %s", OUTPUT_PARQUET)


# --------------------------------
# 16. Main Execution
# --------------------------------

def main():

    df = load_data()

    features = build_feature_dataset(df)

    validate_features(features)

    save_features(features)

    print("\n========== FEATURE ENGINEERING SUMMARY ==========")

    print("Original shape:", df.shape)
    print("Feature dataset shape:", features.shape)

    print("\nGenerated columns:")

    for column in features.columns:
        print("-", column)

    print("\nMissing values:")

    print(
        features.isna()
        .sum()
        .sort_values(ascending=False)
        .head(15)
    )

    print("\nRecords per ticker:")

    print(features["Ticker"].value_counts())

    print("\nFeature engineering completed successfully.")


if __name__ == "__main__":
    main()
