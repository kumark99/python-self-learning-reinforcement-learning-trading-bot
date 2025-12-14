"""
Technical Indicators Module
Calculates various technical indicators used as features for the RL agent.
"""

import pandas as pd
import numpy as np
from ta.trend import SMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands, AverageTrueRange


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to the dataframe.
    
    Args:
        df: DataFrame with OHLCV data
    
    Returns:
        DataFrame with added indicator columns
    """
    df = df.copy()
    
    # Simple Moving Averages
    df['sma_20'] = SMAIndicator(close=df['close'], window=20).sma_indicator()
    df['sma_50'] = SMAIndicator(close=df['close'], window=50).sma_indicator()
    
    # Relative Strength Index
    df['rsi'] = RSIIndicator(close=df['close'], window=14).rsi()
    
    # MACD
    macd = MACD(close=df['close'], window_slow=26, window_fast=12, window_sign=9)
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_diff'] = macd.macd_diff()
    
    # Bollinger Bands
    bb = BollingerBands(close=df['close'], window=20, window_dev=2)
    df['bb_upper'] = bb.bollinger_hband()
    df['bb_lower'] = bb.bollinger_lband()
    df['bb_middle'] = bb.bollinger_mavg()
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
    
    # Average True Range (Volatility)
    df['atr'] = AverageTrueRange(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        window=14
    ).average_true_range()
    
    # Price changes
    df['price_change'] = df['close'].pct_change()
    df['price_change_5d'] = df['close'].pct_change(periods=5)
    
    # Volume changes
    df['volume_change'] = df['volume'].pct_change()
    df['volume_sma_20'] = df['volume'].rolling(window=20).mean()
    
    return df


def normalize_features(df: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    """
    Normalize feature columns to [0, 1] range using min-max scaling.
    
    Args:
        df: DataFrame with features
        feature_columns: List of columns to normalize
    
    Returns:
        DataFrame with normalized features
    """
    df = df.copy()
    
    for col in feature_columns:
        if col in df.columns:
            min_val = df[col].min()
            max_val = df[col].max()
            if max_val != min_val:
                df[col] = (df[col] - min_val) / (max_val - min_val)
            else:
                df[col] = 0.5
    
    return df


def get_signal_from_indicators(row: pd.Series) -> int:
    """
    Generate a simple trading signal based on indicators (for comparison).
    
    Args:
        row: A row of the dataframe with indicator values
    
    Returns:
        1 for buy signal, -1 for sell signal, 0 for hold
    """
    signals = []
    
    # RSI signal
    if row['rsi'] < 30:
        signals.append(1)  # Oversold - Buy
    elif row['rsi'] > 70:
        signals.append(-1)  # Overbought - Sell
    else:
        signals.append(0)
    
    # MACD signal
    if row['macd'] > row['macd_signal']:
        signals.append(1)  # Bullish
    else:
        signals.append(-1)  # Bearish
    
    # SMA crossover signal
    if row['sma_20'] > row['sma_50']:
        signals.append(1)  # Uptrend
    else:
        signals.append(-1)  # Downtrend
    
    # Bollinger Bands signal
    if row['close'] < row['bb_lower']:
        signals.append(1)  # Below lower band - potential buy
    elif row['close'] > row['bb_upper']:
        signals.append(-1)  # Above upper band - potential sell
    else:
        signals.append(0)
    
    # Aggregate signals
    avg_signal = np.mean(signals)
    if avg_signal > 0.25:
        return 1  # Buy
    elif avg_signal < -0.25:
        return -1  # Sell
    else:
        return 0  # Hold


if __name__ == "__main__":
    # Test indicators
    import yfinance as yf
    
    # Fetch sample data
    ticker = yf.Ticker("AAPL")
    df = ticker.history(period="1y")
    df = df.reset_index()
    df.columns = [col.lower().replace(' ', '_') for col in df.columns]
    
    # Add indicators
    df = add_technical_indicators(df)
    
    print("Technical Indicators Added:")
    print(df.tail())
    print("\nColumns:", df.columns.tolist())
