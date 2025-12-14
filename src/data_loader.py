"""
Data Loader Module
Fetches historical stock data using yfinance and preprocesses it for the RL environment.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from .indicators import add_technical_indicators


def fetch_stock_data(
    symbol: str = "AAPL",
    start_date: str = None,
    end_date: str = None,
    period: str = "2y"
) -> pd.DataFrame:
    """
    Fetch historical stock data from Yahoo Finance.
    
    Args:
        symbol: Stock ticker symbol (default: AAPL)
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        period: Alternative to start/end dates (e.g., '1y', '2y', '5y')
    
    Returns:
        DataFrame with OHLCV data
    """
    ticker = yf.Ticker(symbol)
    
    if start_date and end_date:
        df = ticker.history(start=start_date, end=end_date)
    else:
        df = ticker.history(period=period)
    
    # Clean up the dataframe
    df = df.reset_index()
    df.columns = [col.lower().replace(' ', '_') for col in df.columns]
    
    # Keep only relevant columns
    columns_to_keep = ['date', 'open', 'high', 'low', 'close', 'volume']
    df = df[[col for col in columns_to_keep if col in df.columns]]
    
    return df


def prepare_training_data(
    symbol: str = "AAPL",
    period: str = "2y",
    train_ratio: float = 0.8
) -> tuple:
    """
    Prepare training and testing datasets with technical indicators.
    
    Args:
        symbol: Stock ticker symbol
        period: Data period to fetch
        train_ratio: Ratio of data to use for training (rest is for testing)
    
    Returns:
        Tuple of (train_df, test_df)
    """
    # Fetch raw data
    df = fetch_stock_data(symbol=symbol, period=period)
    
    # Add technical indicators
    df = add_technical_indicators(df)
    
    # Drop rows with NaN values (from indicator calculations)
    df = df.dropna().reset_index(drop=True)
    
    # Split into train and test sets
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    
    print(f"Data loaded for {symbol}")
    print(f"  Total samples: {len(df)}")
    print(f"  Training samples: {len(train_df)}")
    print(f"  Testing samples: {len(test_df)}")
    print(f"  Date range: {df['date'].iloc[0]} to {df['date'].iloc[-1]}")
    
    return train_df, test_df


def get_feature_columns() -> list:
    """
    Get the list of feature columns used for the observation space.
    
    Returns:
        List of column names to use as features
    """
    return [
        'close',          # Current price
        'volume',         # Trading volume
        'sma_20',         # 20-day Simple Moving Average
        'sma_50',         # 50-day Simple Moving Average
        'rsi',            # Relative Strength Index
        'macd',           # MACD line
        'macd_signal',    # MACD signal line
        'bb_upper',       # Bollinger Band upper
        'bb_lower',       # Bollinger Band lower
        'atr'             # Average True Range (volatility)
    ]


if __name__ == "__main__":
    # Test the data loader
    train_df, test_df = prepare_training_data(symbol="AAPL", period="2y")
    print("\nSample data:")
    print(train_df.head())
    print("\nFeature columns:", get_feature_columns())
