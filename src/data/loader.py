
"""
MarketMind - Financial Data Acquisition

Downloads five years of daily historical NSE equity data
using Yahoo Finance.

Assets:
    - TCS.NS
    - INFY.NS
    - ITC.NS
    - HDFCBANK.NS
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf


# --------------------------------
# 1. Project Configuration
# --------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

TICKERS = {
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "ITC.NS": "ITC Limited",
    "HDFCBANK.NS": "HDFC Bank",
}

PERIOD = "5y"
INTERVAL = "1d"

REQUIRED_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
]


# --------------------------------
# 2. Logging Configuration
# --------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------
# 3. Normalize Yahoo Finance Columns
# --------------------------------

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize Yahoo Finance columns, including MultiIndex output.
    """

    if isinstance(df.columns, pd.MultiIndex):

        known_columns = set(REQUIRED_COLUMNS)

        for level in range(df.columns.nlevels):

            values = set(df.columns.get_level_values(level))

            if values.intersection(known_columns):

                df.columns = df.columns.get_level_values(level)
                break

    df = df.loc[:, ~df.columns.duplicated()]

    return df


# --------------------------------
# 4. Download Individual Ticker Data
# --------------------------------

def download_ticker_data(
    ticker: str,
    company: str,
) -> pd.DataFrame:

    """
    Download and clean historical data for one NSE ticker.
    """

    logger.info("Downloading %s (%s)", company, ticker)

    df = yf.download(
        tickers=ticker,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=False,
    )

    if df is None or df.empty:
        raise ValueError(f"No data returned for ticker: {ticker}")

    df = normalize_columns(df)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns for {ticker}: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    # Normalize date index
    df.index = pd.to_datetime(df.index)

    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df.index.name = "Date"

    # Remove duplicate dates and sort chronologically
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    # Convert columns to numeric values
    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Report missing observations
    missing = df[REQUIRED_COLUMNS].isna().sum()

    if missing.any():
        logger.warning(
            "Missing observations for %s: %s",
            ticker,
            missing[missing > 0].to_dict(),
        )

    # Check OHLC consistency
    invalid_ohlc = (
        (df["High"] < df["Low"])
        | (df["High"] < df["Open"])
        | (df["High"] < df["Close"])
        | (df["Low"] > df["Open"])
        | (df["Low"] > df["Close"])
    )

    if invalid_ohlc.any():
        logger.warning(
            "%s contains %d inconsistent OHLC rows",
            ticker,
            int(invalid_ohlc.sum()),
        )

    # Add asset information
    df.insert(0, "Ticker", ticker)
    df.insert(1, "Company", company)

    logger.info(
        "%s downloaded successfully: %d rows",
        ticker,
        len(df),
    )

    return df


# --------------------------------
# 5. Download All Assets
# --------------------------------

def download_all_assets():

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_data = []

    manifest = {
        "source": "Yahoo Finance",
        "period": PERIOD,
        "interval": INTERVAL,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "assets": {},
    }

    for ticker, company in TICKERS.items():

        try:
            df = download_ticker_data(ticker, company)

            # Save individual ticker CSV
            filename = ticker.replace(".", "_") + ".csv"

            raw_path = RAW_DIR / filename

            df.to_csv(raw_path)

            all_data.append(df)

            manifest["assets"][ticker] = {
                "company": company,
                "status": "success",
                "rows": len(df),
                "file": str(raw_path.relative_to(ROOT_DIR)),
            }

        except Exception as error:

            logger.exception(
                "Failed to download %s: %s",
                ticker,
                error,
            )

            manifest["assets"][ticker] = {
                "company": company,
                "status": "failed",
                "error": str(error),
            }

    # Stop if every download failed
    if not all_data:

        manifest_path = PROCESSED_DIR / "download_manifest.json"

        with open(manifest_path, "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=4)

        raise RuntimeError(
            "All ticker downloads failed. Check the logs and manifest."
        )

    # Combine all ticker datasets
    combined_df = pd.concat(
        all_data,
        axis=0,
    )

    combined_df = combined_df.reset_index()

    combined_df = combined_df.sort_values(
        by=["Ticker", "Date"]
    ).reset_index(drop=True)

    # Save combined CSV
    csv_path = PROCESSED_DIR / "nse_equities_5y_daily.csv"

    combined_df.to_csv(
        csv_path,
        index=False,
    )

    # Save combined Parquet
    parquet_path = PROCESSED_DIR / "nse_equities_5y_daily.parquet"

    combined_df.to_parquet(
        parquet_path,
        index=False,
    )

    # Update manifest
    manifest["total_rows"] = len(combined_df)
    manifest["successful_assets"] = len(all_data)
    manifest["failed_assets"] = len(TICKERS) - len(all_data)

    manifest_path = PROCESSED_DIR / "download_manifest.json"

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    logger.info("-----------------------------------")
    logger.info("DATA DOWNLOAD COMPLETED")
    logger.info("Total rows: %d", len(combined_df))
    logger.info("Successful assets: %d", len(all_data))
    logger.info("CSV saved: %s", csv_path)
    logger.info("Parquet saved: %s", parquet_path)
    logger.info("-----------------------------------")

    return combined_df


# --------------------------------
# 6. Main Execution
# --------------------------------

if __name__ == "__main__":

    download_all_assets()
