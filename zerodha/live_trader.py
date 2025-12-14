"""
Zerodha Live Trader

This module provides the main live trading functionality using Zerodha Kite Connect API.
It integrates with the trained RL model to execute trades on NSE/BSE.
"""

import time
import logging
from datetime import datetime
from typing import Optional, Tuple
import pandas as pd
import numpy as np

from kiteconnect import KiteConnect

from stable_baselines3 import PPO

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.indicators import add_technical_indicators, normalize_features
from src.data_loader import get_feature_columns
from zerodha.config import ZerodhaConfig
from zerodha.utils import (
    is_market_open,
    is_trading_day,
    calculate_quantity,
    calculate_stop_loss_price,
    calculate_pnl,
    format_currency,
    validate_nse_symbol
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ZerodhaLiveTrader:
    """
    Live trading bot for Zerodha Kite Connect.
    
    This class handles:
    - Connecting to Kite Connect API
    - Fetching real-time and historical data
    - Executing trades based on RL model predictions
    - Managing positions with stop-loss and risk management
    """
    
    def __init__(
        self,
        api_key: str,
        access_token: str,
        model_path: str,
        config: Optional[ZerodhaConfig] = None
    ):
        """
        Initialize the Zerodha live trader.
        
        Args:
            api_key: Kite Connect API key
            access_token: Daily access token (generated via OAuth)
            model_path: Path to the trained PPO model
            config: Optional ZerodhaConfig instance
        """
        # Initialize Kite Connect
        self.kite = KiteConnect(api_key=api_key)
        self.kite.set_access_token(access_token)
        
        # Load configuration
        self.config = config or ZerodhaConfig(api_key=api_key, api_secret="")
        
        # Load trained model
        logger.info(f"Loading model from {model_path}")
        self.model = PPO.load(model_path)
        
        # Trading state
        self.position = 0  # Current position (number of shares)
        self.entry_price = 0.0  # Entry price of current position
        self.balance = None  # Will be fetched from account
        
        # Cache for instruments
        self._instruments_cache = {}
        
        logger.info("ZerodhaLiveTrader initialized successfully")
    
    def get_account_balance(self) -> float:
        """
        Get available margin/balance from Zerodha account.
        
        Returns:
            float: Available balance for trading
        """
        try:
            margins = self.kite.margins(segment="equity")
            available = margins["available"]["live_balance"]
            logger.info(f"Available balance: {format_currency(available)}")
            return available
        except Exception as e:
            logger.error(f"Error fetching balance: {e}")
            raise
    
    def get_positions(self) -> dict:
        """Get current open positions."""
        return self.kite.positions()
    
    def get_holdings(self) -> list:
        """Get delivery holdings."""
        return self.kite.holdings()
    
    def get_instrument_token(self, symbol: str, exchange: str = "NSE") -> int:
        """
        Get instrument token for a symbol.
        
        Args:
            symbol: Trading symbol (e.g., RELIANCE)
            exchange: Exchange (NSE or BSE)
            
        Returns:
            int: Instrument token
        """
        cache_key = f"{exchange}:{symbol}"
        
        if cache_key in self._instruments_cache:
            return self._instruments_cache[cache_key]
        
        instruments = self.kite.instruments(exchange)
        
        for instrument in instruments:
            if instrument["tradingsymbol"] == symbol:
                self._instruments_cache[cache_key] = instrument["instrument_token"]
                return instrument["instrument_token"]
        
        raise ValueError(f"Symbol {symbol} not found on {exchange}")
    
    def get_historical_data(
        self,
        symbol: str,
        days: int = 60,
        interval: str = "day"
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data for a symbol.
        
        Args:
            symbol: Trading symbol
            days: Number of days of history
            interval: Candle interval (minute, day, etc.)
            
        Returns:
            pd.DataFrame: Historical OHLCV data
        """
        instrument_token = self.get_instrument_token(symbol)
        
        from_date = datetime.now() - pd.Timedelta(days=days)
        to_date = datetime.now()
        
        data = self.kite.historical_data(
            instrument_token=instrument_token,
            from_date=from_date,
            to_date=to_date,
            interval=interval
        )
        
        df = pd.DataFrame(data)
        df.columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
        df.set_index("Date", inplace=True)
        
        logger.info(f"Fetched {len(df)} candles for {symbol}")
        return df
    
    def get_live_price(self, symbol: str) -> float:
        """
        Get current market price for a symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            float: Last traded price
        """
        quote = self.kite.quote(f"NSE:{symbol}")
        price = quote[f"NSE:{symbol}"]["last_price"]
        return price
    
    def get_quote(self, symbol: str) -> dict:
        """
        Get full quote data for a symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            dict: Quote data including price, volume, OHLC, etc.
        """
        quote = self.kite.quote(f"NSE:{symbol}")
        return quote[f"NSE:{symbol}"]
    
    def prepare_observation(self, df: pd.DataFrame, symbol: str) -> np.ndarray:
        """
        Prepare observation vector for the RL model.
        
        Args:
            df: Historical OHLCV data with indicators
            symbol: Trading symbol (for live price)
            
        Returns:
            np.ndarray: Observation vector for the model
        """
        # Add technical indicators
        df = add_technical_indicators(df)
        df = normalize_features(df)
        
        # Get latest row
        latest = df.iloc[-1]
        
        # Get feature columns (technical indicators)
        feature_cols = get_feature_columns()
        features = latest[feature_cols].values
        
        # Add account state
        if self.balance is None:
            self.balance = self.get_account_balance()
        
        current_price = self.get_live_price(symbol)
        
        account_state = np.array([
            self.balance / 100000,  # Normalize (assuming ~1L capital)
            float(self.position > 0),  # Has position: 1 or 0
            self.entry_price / current_price if self.entry_price > 0 else 0
        ])
        
        observation = np.concatenate([features, account_state])
        return observation.astype(np.float32)
    
    def place_order(
        self,
        symbol: str,
        transaction_type: str,
        quantity: int,
        order_type: str = "MARKET",
        price: float = None
    ) -> dict:
        """
        Place an order on Zerodha.
        
        Args:
            symbol: Trading symbol
            transaction_type: "BUY" or "SELL"
            quantity: Number of shares
            order_type: "MARKET" or "LIMIT"
            price: Limit price (required for LIMIT orders)
            
        Returns:
            dict: Order result with order_id or error
        """
        try:
            order_params = {
                "variety": self.kite.VARIETY_REGULAR,
                "exchange": self.kite.EXCHANGE_NSE,
                "tradingsymbol": symbol,
                "transaction_type": (
                    self.kite.TRANSACTION_TYPE_BUY 
                    if transaction_type == "BUY" 
                    else self.kite.TRANSACTION_TYPE_SELL
                ),
                "quantity": quantity,
                "product": (
                    self.kite.PRODUCT_MIS 
                    if self.config.default_product == "MIS" 
                    else self.kite.PRODUCT_CNC
                ),
                "order_type": (
                    self.kite.ORDER_TYPE_MARKET 
                    if order_type == "MARKET" 
                    else self.kite.ORDER_TYPE_LIMIT
                )
            }
            
            if order_type == "LIMIT" and price:
                order_params["price"] = price
            
            order_id = self.kite.place_order(**order_params)
            
            logger.info(
                f"Order placed: {transaction_type} {quantity} {symbol}, "
                f"Order ID: {order_id}"
            )
            
            return {"order_id": order_id, "status": "success"}
            
        except Exception as e:
            logger.error(f"Order failed: {e}")
            return {"error": str(e), "status": "failed"}
    
    def execute_action(self, action: int, symbol: str) -> dict:
        """
        Execute trading action based on model prediction.
        
        Args:
            action: Model output (0=Hold, 1=Buy, 2=Sell)
            symbol: Trading symbol
            
        Returns:
            dict: Action result
        """
        current_price = self.get_live_price(symbol)
        result = {"action": "HOLD", "executed": False}
        
        if action == 1 and self.position == 0:  # BUY
            # Calculate quantity based on position sizing
            if self.balance is None:
                self.balance = self.get_account_balance()
            
            quantity = calculate_quantity(
                balance=self.balance,
                price=current_price,
                position_size_percent=self.config.max_position_size
            )
            
            order_result = self.place_order(symbol, "BUY", quantity)
            
            if order_result["status"] == "success":
                self.position = quantity
                self.entry_price = current_price
                self.balance -= current_price * quantity
                
                logger.info(
                    f"BOUGHT {quantity} shares of {symbol} at "
                    f"{format_currency(current_price)}"
                )
                
                result = {
                    "action": "BUY",
                    "executed": True,
                    "quantity": quantity,
                    "price": current_price,
                    "order_id": order_result["order_id"]
                }
            
        elif action == 2 and self.position > 0:  # SELL
            order_result = self.place_order(symbol, "SELL", self.position)
            
            if order_result["status"] == "success":
                pnl_data = calculate_pnl(
                    self.entry_price,
                    current_price,
                    self.position
                )
                
                logger.info(
                    f"SOLD {self.position} shares of {symbol} at "
                    f"{format_currency(current_price)}, "
                    f"P&L: {format_currency(pnl_data['gross_pnl'])} "
                    f"({pnl_data['pnl_percent']:.2f}%)"
                )
                
                self.balance += current_price * self.position
                
                result = {
                    "action": "SELL",
                    "executed": True,
                    "quantity": self.position,
                    "price": current_price,
                    "pnl": pnl_data["gross_pnl"],
                    "pnl_percent": pnl_data["pnl_percent"],
                    "order_id": order_result["order_id"]
                }
                
                self.position = 0
                self.entry_price = 0
        
        else:  # HOLD
            logger.info(
                f"HOLDING - {symbol} Price: {format_currency(current_price)}, "
                f"Position: {self.position}"
            )
            result = {
                "action": "HOLD",
                "executed": False,
                "current_price": current_price,
                "position": self.position
            }
        
        return result
    
    def check_stop_loss(self, symbol: str) -> bool:
        """
        Check if stop-loss should be triggered.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            bool: True if stop-loss is triggered
        """
        if self.position <= 0:
            return False
        
        current_price = self.get_live_price(symbol)
        stop_loss_price = calculate_stop_loss_price(
            self.entry_price,
            self.config.max_loss_percent
        )
        
        if current_price <= stop_loss_price:
            loss_percent = (self.entry_price - current_price) / self.entry_price * 100
            logger.warning(
                f"STOP LOSS TRIGGERED! "
                f"Entry: {format_currency(self.entry_price)}, "
                f"Current: {format_currency(current_price)}, "
                f"Loss: {loss_percent:.2f}%"
            )
            return True
        
        return False
    
    def run(
        self,
        symbol: str,
        interval_seconds: int = 60,
        max_iterations: Optional[int] = None
    ):
        """
        Main trading loop.
        
        Args:
            symbol: Trading symbol to trade
            interval_seconds: Seconds between each check
            max_iterations: Maximum number of iterations (None for infinite)
        """
        # Validate symbol
        if not validate_nse_symbol(symbol):
            raise ValueError(f"Invalid symbol: {symbol}")
        
        logger.info("=" * 60)
        logger.info(f"Starting live trading for {symbol}")
        logger.info(f"Product type: {self.config.default_product}")
        logger.info(f"Max position size: {self.config.max_position_size * 100}%")
        logger.info(f"Stop-loss: {self.config.max_loss_percent * 100}%")
        logger.info("=" * 60)
        
        # Get initial balance
        self.balance = self.get_account_balance()
        logger.info(f"Starting balance: {format_currency(self.balance)}")
        
        iteration = 0
        
        while True:
            try:
                # Check iteration limit
                if max_iterations and iteration >= max_iterations:
                    logger.info(f"Reached max iterations ({max_iterations})")
                    break
                
                iteration += 1
                
                # Check if trading day
                if not is_trading_day():
                    logger.info("Not a trading day. Waiting...")
                    time.sleep(300)
                    continue
                
                # Check market hours
                if not is_market_open():
                    logger.info("Market closed. Waiting for market to open...")
                    time.sleep(60)
                    continue
                
                # Check stop-loss first
                if self.check_stop_loss(symbol):
                    self.execute_action(2, symbol)  # Force sell
                    continue
                
                # Fetch historical data
                df = self.get_historical_data(symbol, days=60)
                
                # Prepare observation for model
                observation = self.prepare_observation(df, symbol)
                
                # Get model prediction
                action, _ = self.model.predict(observation, deterministic=True)
                
                # Log prediction
                action_names = {0: "HOLD", 1: "BUY", 2: "SELL"}
                logger.info(f"Model prediction: {action_names.get(int(action), action)}")
                
                # Execute action
                result = self.execute_action(int(action), symbol)
                
                # Wait for next interval
                logger.info(f"Waiting {interval_seconds}s for next check...")
                time.sleep(interval_seconds)
                
            except KeyboardInterrupt:
                logger.info("Received interrupt signal. Stopping trader...")
                break
                
            except Exception as e:
                logger.error(f"Error in trading loop: {e}")
                time.sleep(60)  # Wait before retrying
        
        # Final summary
        logger.info("=" * 60)
        logger.info("Trading session ended")
        logger.info(f"Final balance: {format_currency(self.balance)}")
        logger.info(f"Open position: {self.position} shares")
        logger.info("=" * 60)
