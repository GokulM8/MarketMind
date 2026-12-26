
"""
MarketMind - Exploratory Data Analysis

Explores historical NSE equity data:
- TCS
- INFY
- ITC
- HDFCBANK
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------
# 1. Configuration
# --------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "nse_equities_5y_daily.csv"
)

REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# --------------------------------
# 2. Load Dataset
# --------------------------------

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values(
        ["Ticker", "Date"]
    ).reset_index(drop=True)

    print("\nDataset loaded successfully")
    print("Shape:", df.shape)

    return df


# --------------------------------
# 3. Dataset Overview
# --------------------------------

def dataset_overview(df):

    print("\n========== DATASET OVERVIEW ==========")

    print("\nFirst five records:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nStatistical summary:")
    print(df.describe(include="all"))

    print("\nRecords per ticker:")
    print(df["Ticker"].value_counts())

    print("\nDate coverage:")
    print(
        df.groupby("Ticker")["Date"].agg(
            ["min", "max", "count"]
        )
    )


# --------------------------------
# 4. Data Quality Analysis
# --------------------------------

def data_quality(df):

    print("\n========== DATA QUALITY ==========")

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nDuplicate ticker-date combinations:")
    print(
        df.duplicated(
            subset=["Ticker", "Date"]
        ).sum()
    )

    print("\nMissing adjusted closing prices:")
    print(
        df.groupby("Ticker")["Adj Close"]
        .apply(lambda x: x.isna().sum())
    )


# --------------------------------
# 5. Feature Preparation for EDA
# --------------------------------

def prepare_returns(df):

    df = df.copy()

    df = df.sort_values(
        ["Ticker", "Date"]
    )

    # Daily adjusted close-to-close returns
    df["Daily_Return"] = (
        df.groupby("Ticker")["Adj Close"]
        .pct_change(fill_method=None)
    )

    # Daily trading range as a percentage of low
    df["Daily_Range_Pct"] = (
        (df["High"] - df["Low"])
        / df["Low"]
    ) * 100

    # Rolling 20-day return volatility
    df["Volatility_20D"] = (
        df.groupby("Ticker")["Daily_Return"]
        .transform(
            lambda x: x.rolling(20).std()
            * np.sqrt(252)
        )
    )

    return df


# --------------------------------
# 6. Adjusted Closing Price Trends
# --------------------------------

def plot_price_trends(df):

    plt.figure(figsize=(14, 7))

    for ticker, group in df.groupby("Ticker"):

        plt.plot(
            group["Date"],
            group["Adj Close"],
            label=ticker,
        )

    plt.title("Historical Adjusted Closing Prices")
    plt.xlabel("Date")
    plt.ylabel("Adjusted Close")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "adjusted_close_prices.png",
        dpi=300,
    )

    plt.close()


# --------------------------------
# 7. Daily Return Distribution
# --------------------------------

def plot_return_distribution(df):

    plt.figure(figsize=(12, 7))

    sns.histplot(
        data=df.dropna(subset=["Daily_Return"]),
        x="Daily_Return",
        hue="Ticker",
        bins=100,
        element="step",
        stat="density",
        common_norm=False,
    )

    plt.title("Daily Return Distribution")
    plt.xlabel("Daily Return")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "daily_return_distribution.png",
        dpi=300,
    )

    plt.close()


# --------------------------------
# 8. Rolling Volatility
# --------------------------------

def plot_volatility(df):

    plt.figure(figsize=(14, 7))

    for ticker, group in df.groupby("Ticker"):

        plt.plot(
            group["Date"],
            group["Volatility_20D"],
            label=ticker,
        )

    plt.title("20-Day Rolling Annualized Volatility")
    plt.xlabel("Date")
    plt.ylabel("Annualized Volatility")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "rolling_volatility.png",
        dpi=300,
    )

    plt.close()


# --------------------------------
# 9. Correlation Analysis
# --------------------------------

def correlation_analysis(df):

    returns = df.pivot(
        index="Date",
        columns="Ticker",
        values="Daily_Return",
    )

    correlation = returns.corr()

    print("\n========== RETURN CORRELATION ==========")
    print(correlation)

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
    )

    plt.title("Daily Return Correlation Matrix")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "return_correlation.png",
        dpi=300,
    )

    plt.close()


# --------------------------------
# 10. Return Statistics
# --------------------------------

def return_statistics(df):

    returns = df.dropna(
        subset=["Daily_Return"]
    )

    statistics = (
        returns.groupby("Ticker")["Daily_Return"]
        .agg(
            Mean_Return="mean",
            Return_Std="std",
            Minimum_Return="min",
            Maximum_Return="max",
            Skewness="skew",
        )
    )

    statistics["Annualized_Volatility"] = (
        statistics["Return_Std"] * np.sqrt(252)
    )

    print("\n========== RETURN STATISTICS ==========")
    print(statistics)

    statistics.to_csv(
        REPORT_DIR / "return_statistics.csv"
    )


# --------------------------------
# 11. Main Execution
# --------------------------------

def main():

    df = load_data()

    dataset_overview(df)

    data_quality(df)

    df = prepare_returns(df)

    plot_price_trends(df)

    plot_return_distribution(df)

    plot_volatility(df)

    correlation_analysis(df)

    return_statistics(df)

    print("\nEDA completed successfully.")

    print("Figures saved in:", FIGURE_DIR)


if __name__ == "__main__":
    main()
