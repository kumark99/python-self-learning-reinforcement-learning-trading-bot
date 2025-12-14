"""
Utility functions for Zerodha trading.

This module provides helper functions for market hours, symbol validation,
and other common operations.
"""

from datetime import datetime, time as dt_time
from typing import Optional, List, Dict
import logging

logger = logging.getLogger(__name__)


def is_market_open() -> bool:
    """
    Check if NSE market is currently open.
    
    Market Hours (IST):
    - Pre-open: 9:00 AM - 9:15 AM
    - Regular: 9:15 AM - 3:30 PM
    - Post-close: 3:40 PM - 4:00 PM
    
    Returns:
        bool: True if market is open for regular trading
    """
    now = datetime.now().time()
    market_open = dt_time(9, 15)
    market_close = dt_time(15, 30)
    
    return market_open <= now <= market_close


def is_trading_day() -> bool:
    """
    Check if today is a trading day (Monday to Friday).
    
    Note: This doesn't account for market holidays.
    For production, integrate with NSE holiday calendar.
    
    Returns:
        bool: True if today is a weekday
    """
    return datetime.now().weekday() < 5  # Monday = 0, Friday = 4


def time_until_market_open() -> Optional[int]:
    """
    Calculate seconds until market opens.
    
    Returns:
        int: Seconds until market opens, or None if market is already open
    """
    now = datetime.now()
    market_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
    
    if now.time() >= dt_time(9, 15):
        return None  # Market already opened today
    
    delta = market_open - now
    return int(delta.total_seconds())


def time_until_market_close() -> Optional[int]:
    """
    Calculate seconds until market closes.
    
    Returns:
        int: Seconds until market closes, or None if market is already closed
    """
    now = datetime.now()
    market_close = now.replace(hour=15, minute=30, second=0, microsecond=0)
    
    if now.time() >= dt_time(15, 30):
        return None  # Market already closed today
    
    if now.time() < dt_time(9, 15):
        return None  # Market hasn't opened yet
    
    delta = market_close - now
    return int(delta.total_seconds())


def validate_nse_symbol(symbol: str) -> bool:
    """
    Basic validation for NSE symbol format.
    
    Args:
        symbol: Stock symbol to validate
        
    Returns:
        bool: True if symbol format is valid
    """
    if not symbol:
        return False
    
    # NSE symbols are typically uppercase alphanumeric
    # Some may have special characters like & (M&M)
    valid_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789&-")
    return all(c in valid_chars for c in symbol.upper())


def format_currency(amount: float) -> str:
    """
    Format amount in Indian Rupees.
    
    Args:
        amount: Amount to format
        
    Returns:
        str: Formatted string with ₹ symbol
    """
    if amount >= 10000000:  # 1 crore
        return f"₹{amount/10000000:.2f} Cr"
    elif amount >= 100000:  # 1 lakh
        return f"₹{amount/100000:.2f} L"
    else:
        return f"₹{amount:,.2f}"


def calculate_quantity(
    balance: float,
    price: float,
    position_size_percent: float = 0.1,
    lot_size: int = 1
) -> int:
    """
    Calculate the number of shares to buy based on position sizing.
    
    Args:
        balance: Available balance
        price: Current stock price
        position_size_percent: Max percentage of balance per trade (default 10%)
        lot_size: Minimum lot size (default 1 for equity)
        
    Returns:
        int: Number of shares to buy
    """
    max_investment = balance * position_size_percent
    raw_quantity = max_investment / price
    
    # Round down to nearest lot size
    quantity = int(raw_quantity / lot_size) * lot_size
    
    return max(lot_size, quantity)  # At least one lot


def calculate_stop_loss_price(
    entry_price: float,
    stop_loss_percent: float = 0.02,
    is_long: bool = True
) -> float:
    """
    Calculate stop-loss price.
    
    Args:
        entry_price: Entry price of the position
        stop_loss_percent: Stop-loss percentage (default 2%)
        is_long: True for long position, False for short
        
    Returns:
        float: Stop-loss price
    """
    if is_long:
        return entry_price * (1 - stop_loss_percent)
    else:
        return entry_price * (1 + stop_loss_percent)


def calculate_target_price(
    entry_price: float,
    target_percent: float = 0.04,
    is_long: bool = True
) -> float:
    """
    Calculate target price.
    
    Args:
        entry_price: Entry price of the position
        target_percent: Target percentage (default 4%)
        is_long: True for long position, False for short
        
    Returns:
        float: Target price
    """
    if is_long:
        return entry_price * (1 + target_percent)
    else:
        return entry_price * (1 - target_percent)


def calculate_pnl(
    entry_price: float,
    exit_price: float,
    quantity: int,
    is_long: bool = True
) -> Dict[str, float]:
    """
    Calculate profit/loss for a trade.
    
    Args:
        entry_price: Entry price
        exit_price: Exit price
        quantity: Number of shares
        is_long: True for long position
        
    Returns:
        dict: Dictionary with pnl, pnl_percent, and gross_pnl
    """
    if is_long:
        gross_pnl = (exit_price - entry_price) * quantity
    else:
        gross_pnl = (entry_price - exit_price) * quantity
    
    pnl_percent = ((exit_price - entry_price) / entry_price) * 100
    if not is_long:
        pnl_percent = -pnl_percent
    
    return {
        "gross_pnl": gross_pnl,
        "pnl_percent": pnl_percent,
        "entry_value": entry_price * quantity,
        "exit_value": exit_price * quantity
    }


# Popular NSE stocks for reference
NIFTY_50_STOCKS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "SBIN", "BHARTIARTL", "KOTAKBANK", "ITC",
    "LT", "AXISBANK", "ASIANPAINT", "MARUTI", "HCLTECH",
    "SUNPHARMA", "TITAN", "BAJFINANCE", "WIPRO", "ULTRACEMCO",
    "NESTLEIND", "TECHM", "POWERGRID", "NTPC", "M&M",
    "ONGC", "TATASTEEL", "JSWSTEEL", "ADANIENT", "ADANIPORTS",
    "COALINDIA", "BAJAJFINSV", "GRASIM", "DIVISLAB", "BRITANNIA",
    "DRREDDY", "CIPLA", "EICHERMOT", "APOLLOHOSP", "SBILIFE",
    "TATACONSUM", "HINDALCO", "INDUSINDBK", "HDFCLIFE", "BPCL",
    "UPL", "HEROMOTOCO", "BAJAJ-AUTO", "TATAMOTORS", "LTIM"
]


def get_popular_stocks() -> List[str]:
    """Get list of popular NIFTY 50 stocks."""
    return NIFTY_50_STOCKS.copy()
