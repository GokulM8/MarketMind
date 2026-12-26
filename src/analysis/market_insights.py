
"""
MarketMind - Market Insights Generator

Converts quantitative EDA results into human-readable
market insights for the MarketMind platform.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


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
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252


# --------------------------------
# 2. Load and Prepare Data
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

    df["Daily_Return"] = (
        df.groupby("Ticker")["Adj Close"]
        .pct_change(fill_method=None)
    )

    return df


# --------------------------------
# 3. Calculate Asset Statistics
# --------------------------------

def calculate_asset_statistics(df):

    records = []

    for ticker, group in df.groupby("Ticker"):

        returns = group["Daily_Return"].dropna()

        if returns.empty:
            continue

        mean_return = returns.mean()
        daily_volatility = returns.std()

        annualized_return = (
            (1 + mean_return) ** TRADING_DAYS - 1
        )

        annualized_volatility = (
            daily_volatility * np.sqrt(TRADING_DAYS)
        )

        cumulative_return = (
            group["Adj Close"].iloc[-1]
            / group["Adj Close"].iloc[0]
        ) - 1

        records.append({
            "Ticker": ticker,
            "Company": group["Company"].iloc[0],
            "Mean_Daily_Return": mean_return,
            "Annualized_Return": annualized_return,
            "Annualized_Volatility": annualized_volatility,
            "Cumulative_Return": cumulative_return,
            "Observations": len(group),
            "Start_Date": group["Date"].min(),
            "End_Date": group["Date"].max(),
        })

    return pd.DataFrame(records)


# --------------------------------
# 4. Calculate Correlations
# --------------------------------

def calculate_correlations(df):

    returns = df.pivot(
        index="Date",
        columns="Ticker",
        values="Daily_Return",
    )

    return returns.corr()


# --------------------------------
# 5. Generate Human-Readable Insights
# --------------------------------

def generate_insights(df, statistics, correlation):

    insights = []

    # Overall dataset overview
    total_records = len(df)
    total_assets = df["Ticker"].nunique()

    start_date = df["Date"].min().strftime("%d %b %Y")
    end_date = df["Date"].max().strftime("%d %b %Y")

    insights.append(
        "MARKET OVERVIEW\n"
        f"MarketMind analysed {total_records:,} daily "
        f"observations across {total_assets} NSE equities, "
        f"covering {start_date} to {end_date}."
    )

    # Data quality
    missing_values = int(df.isna().sum().sum())

    duplicate_records = int(
        df.duplicated(
            subset=["Ticker", "Date"]
        ).sum()
    )

    insights.append(
        "DATA QUALITY\n"
        f"The dataset contains {missing_values} missing "
        f"field values and {duplicate_records} duplicate "
        "ticker-date records."
    )

    # Highest and lowest volatility
    highest_volatility = statistics.loc[
        statistics["Annualized_Volatility"].idxmax()
    ]

    lowest_volatility = statistics.loc[
        statistics["Annualized_Volatility"].idxmin()
    ]

    insights.append(
        "VOLATILITY INSIGHT\n"
        f"{highest_volatility['Company']} "
        f"({highest_volatility['Ticker']}) recorded the "
        f"highest annualized historical volatility at "
        f"{highest_volatility['Annualized_Volatility']:.2%}. "
        f"{lowest_volatility['Company']} "
        f"({lowest_volatility['Ticker']}) recorded the "
        f"lowest at "
        f"{lowest_volatility['Annualized_Volatility']:.2%}. "
        "Volatility measures the variability of returns; "
        "it does not independently indicate investment quality."
    )

    # Highest cumulative return
    best_performer = statistics.loc[
        statistics["Cumulative_Return"].idxmax()
    ]

    worst_performer = statistics.loc[
        statistics["Cumulative_Return"].idxmin()
    ]

    insights.append(
        "HISTORICAL PRICE PERFORMANCE\n"
        f"{best_performer['Company']} had the highest "
        f"cumulative adjusted-price change in this sample "
        f"at {best_performer['Cumulative_Return']:.2%}. "
        f"{worst_performer['Company']} had the lowest at "
        f"{worst_performer['Cumulative_Return']:.2%}. "
        "These are historical price changes, not forecasts."
    )

    # Average daily return
    overall_average = statistics[
        "Mean_Daily_Return"
    ].mean()

    direction = (
        "positive"
        if overall_average > 0
        else "negative"
        if overall_average < 0
        else "approximately zero"
    )

    insights.append(
        "AVERAGE DAILY RETURN\n"
        f"The average of the four stocks' mean daily "
        f"returns was {overall_average:.4%}. "
        f"This sample-level average was {direction}."
    )

    # Strongest correlation
    pairs = []

    for first, second in combinations(
        correlation.columns,
        2,
    ):

        value = correlation.loc[first, second]

        pairs.append({
            "First": first,
            "Second": second,
            "Correlation": value,
        })

    strongest_pair = max(
        pairs,
        key=lambda x: abs(x["Correlation"]),
    )

    correlation_value = strongest_pair["Correlation"]

    relationship = (
        "positive"
        if correlation_value > 0
        else "negative"
    )

    insights.append(
        "CORRELATION INSIGHT\n"
        f"{strongest_pair['First']} and "
        f"{strongest_pair['Second']} had the strongest "
        f"absolute daily-return correlation "
        f"({correlation_value:.3f}), indicating a "
        f"{relationship} historical relationship. "
        "Correlation describes how returns moved together; "
        "it does not establish causation or predictability."
    )

    # Zero-volume observations
    zero_volume = int((df["Volume"] == 0).sum())

    insights.append(
        "TRADING ACTIVITY\n"
        f"The dataset contains {zero_volume:,} observations "
        "with zero reported trading volume. These records "
        "should be investigated before modelling."
    )

    return insights


# --------------------------------
# 6. Create Markdown Report
# --------------------------------

def save_report(insights, statistics):

    report_path = REPORT_DIR / "market_overview.md"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write("# MarketMind | Market Overview\n\n")

        file.write(
            "## AI-readable research insights\n\n"
        )

        for insight in insights:

            heading, description = insight.split("\n", 1)

            file.write(f"### {heading}\n\n")
            file.write(f"{description}\n\n")

        file.write("## Asset Statistics\n\n")

        display = statistics.copy()

        for column in [
            "Mean_Daily_Return",
            "Annualized_Return",
            "Annualized_Volatility",
            "Cumulative_Return",
        ]:
            display[column] = display[column].map(
                lambda x: f"{x:.2%}"
            )

        file.write(
            display.to_markdown(index=False)
        )

        file.write(
            "\n\n---\n"
            "Educational research summary. "
            "Historical results do not guarantee future performance.\n"
        )

    print(f"\nReport saved: {report_path}")


# --------------------------------
# 7. Main Execution
# --------------------------------

def main():

    print("\nGenerating MarketMind insights...\n")

    df = load_data()

    statistics = calculate_asset_statistics(df)

    correlation = calculate_correlations(df)

    insights = generate_insights(
        df,
        statistics,
        correlation,
    )

    print("=" * 65)
    print("MARKETMIND | MARKET OVERVIEW")
    print("=" * 65)

    for insight in insights:

        heading, description = insight.split("\n", 1)

        print(f"\n{heading}")
        print("-" * len(heading))
        print(description)

    print("\nASSET STATISTICS")
    print(statistics.to_string(index=False))

    save_report(insights, statistics)

    print("\nInsight generation completed.")


if __name__ == "__main__":
    main()
