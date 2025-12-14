"""
Custom Trading Environment for Reinforcement Learning
Implements a Gymnasium-compatible environment for stock trading.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Optional, Tuple


class TradingEnv(gym.Env):
    """
    A custom trading environment for reinforcement learning.
    
    The agent can take three actions: Buy, Sell, or Hold.
    
    Reward System:
    - Positive reward when portfolio value increases (profit)
    - Negative reward when portfolio value decreases (loss)
    - Small penalty for each trade (transaction cost)
    
    This is a self-learning system where the agent learns from its
    successes (profits) and failures (losses).
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000.0,
        transaction_fee_percent: float = 0.001,  # 0.1% per trade
        feature_columns: list = None,
        render_mode: str = None
    ):
        """
        Initialize the trading environment.
        
        Args:
            df: DataFrame with price data and features
            initial_balance: Starting cash balance
            transaction_fee_percent: Fee per transaction (default 0.1%)
            feature_columns: List of columns to use as observation features
            render_mode: Render mode ('human' or None)
        """
        super().__init__()
        
        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.transaction_fee_percent = transaction_fee_percent
        self.render_mode = render_mode
        
        # Default feature columns if not specified
        if feature_columns is None:
            self.feature_columns = [
                'close', 'volume', 'sma_20', 'sma_50', 'rsi',
                'macd', 'macd_signal', 'bb_upper', 'bb_lower', 'atr'
            ]
        else:
            self.feature_columns = feature_columns
        
        # Filter to only include columns that exist in the dataframe
        self.feature_columns = [col for col in self.feature_columns if col in self.df.columns]
        
        # Define action space: 0=Hold, 1=Buy, 2=Sell
        self.action_space = spaces.Discrete(3)
        
        # Define observation space
        # Features: technical indicators + account info (balance_ratio, shares_held_ratio, unrealized_pnl_ratio)
        n_features = len(self.feature_columns) + 3
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(n_features,),
            dtype=np.float32
        )
        
        # Initialize state variables
        self.reset()
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        """
        Reset the environment to initial state.
        
        Returns:
            observation: Initial observation
            info: Additional information
        """
        super().reset(seed=seed)
        
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0
        self.avg_buy_price = 0.0
        self.total_shares_bought = 0
        self.total_shares_sold = 0
        self.total_trades = 0
        
        # Track portfolio value for reward calculation
        self.prev_portfolio_value = self.initial_balance
        
        # Trade history for analysis
        self.trade_history = []
        self.portfolio_values = [self.initial_balance]
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: 0=Hold, 1=Buy, 2=Sell
        
        Returns:
            observation: Current observation
            reward: Reward for this step (profit = positive, loss = negative)
            terminated: Whether the episode is done
            truncated: Whether the episode was truncated
            info: Additional information
        """
        current_price = self.df.loc[self.current_step, 'close']
        
        # Execute action
        if action == 1:  # Buy
            self._buy(current_price)
        elif action == 2:  # Sell
            self._sell(current_price)
        # action == 0: Hold - do nothing
        
        # Calculate current portfolio value
        current_portfolio_value = self.balance + (self.shares_held * current_price)
        
        # REWARD: Change in portfolio value (profit = positive reward, loss = negative)
        reward = current_portfolio_value - self.prev_portfolio_value
        
        # Update previous portfolio value
        self.prev_portfolio_value = current_portfolio_value
        self.portfolio_values.append(current_portfolio_value)
        
        # Move to next step
        self.current_step += 1
        
        # Check if episode is done
        terminated = self.current_step >= len(self.df) - 1
        truncated = False
        
        # Get next observation
        observation = self._get_observation()
        info = self._get_info()
        
        if self.render_mode == 'human':
            self.render()
        
        return observation, reward, terminated, truncated, info
    
    def _buy(self, price: float) -> None:
        """Execute a buy action."""
        if self.balance <= 0:
            return
        
        # Calculate how many shares we can buy (use all available balance)
        max_shares = self.balance / (price * (1 + self.transaction_fee_percent))
        shares_to_buy = int(max_shares)  # Buy whole shares only
        
        if shares_to_buy > 0:
            cost = shares_to_buy * price
            fee = cost * self.transaction_fee_percent
            
            # Update average buy price
            total_cost = (self.avg_buy_price * self.shares_held) + cost
            self.shares_held += shares_to_buy
            self.avg_buy_price = total_cost / self.shares_held if self.shares_held > 0 else 0
            
            self.balance -= (cost + fee)
            self.total_shares_bought += shares_to_buy
            self.total_trades += 1
            
            self.trade_history.append({
                'step': self.current_step,
                'action': 'BUY',
                'shares': shares_to_buy,
                'price': price,
                'fee': fee,
                'balance': self.balance
            })
    
    def _sell(self, price: float) -> None:
        """Execute a sell action."""
        if self.shares_held <= 0:
            return
        
        # Sell all shares
        shares_to_sell = self.shares_held
        revenue = shares_to_sell * price
        fee = revenue * self.transaction_fee_percent
        
        self.balance += (revenue - fee)
        self.shares_held = 0
        self.avg_buy_price = 0.0
        self.total_shares_sold += shares_to_sell
        self.total_trades += 1
        
        self.trade_history.append({
            'step': self.current_step,
            'action': 'SELL',
            'shares': shares_to_sell,
            'price': price,
            'fee': fee,
            'balance': self.balance
        })
    
    def _get_observation(self) -> np.ndarray:
        """Get the current observation (state)."""
        # Get technical indicator features
        features = self.df.loc[self.current_step, self.feature_columns].values.astype(np.float32)
        
        # Normalize features (simple min-max based on current price)
        current_price = self.df.loc[self.current_step, 'close']
        
        # Add account information (normalized)
        balance_ratio = self.balance / self.initial_balance
        shares_value = self.shares_held * current_price
        shares_ratio = shares_value / self.initial_balance if self.initial_balance > 0 else 0
        
        # Unrealized PNL ratio
        if self.shares_held > 0:
            unrealized_pnl = (current_price - self.avg_buy_price) * self.shares_held
            unrealized_pnl_ratio = unrealized_pnl / self.initial_balance
        else:
            unrealized_pnl_ratio = 0.0
        
        account_info = np.array([balance_ratio, shares_ratio, unrealized_pnl_ratio], dtype=np.float32)
        
        # Combine all features
        observation = np.concatenate([features, account_info])
        
        # Handle NaN values
        observation = np.nan_to_num(observation, nan=0.0, posinf=1e6, neginf=-1e6)
        
        return observation
    
    def _get_info(self) -> dict:
        """Get additional information about the current state."""
        current_price = self.df.loc[self.current_step, 'close']
        portfolio_value = self.balance + (self.shares_held * current_price)
        
        return {
            'step': self.current_step,
            'balance': self.balance,
            'shares_held': self.shares_held,
            'portfolio_value': portfolio_value,
            'total_trades': self.total_trades,
            'current_price': current_price,
            'profit_loss': portfolio_value - self.initial_balance,
            'profit_loss_pct': ((portfolio_value / self.initial_balance) - 1) * 100
        }
    
    def render(self) -> None:
        """Render the current state."""
        info = self._get_info()
        profit_loss = info['profit_loss']
        pnl_str = f"+${profit_loss:.2f}" if profit_loss >= 0 else f"-${abs(profit_loss):.2f}"
        
        print(f"Step {info['step']:4d} | "
              f"Balance: ${info['balance']:,.2f} | "
              f"Shares: {info['shares_held']:4d} | "
              f"Portfolio: ${info['portfolio_value']:,.2f} | "
              f"P/L: {pnl_str} ({info['profit_loss_pct']:+.2f}%)")
    
    def get_portfolio_stats(self) -> dict:
        """Get final portfolio statistics."""
        final_value = self.portfolio_values[-1]
        initial_value = self.initial_balance
        
        # Calculate returns
        total_return = (final_value - initial_value) / initial_value * 100
        
        # Calculate max drawdown
        peak = self.portfolio_values[0]
        max_drawdown = 0
        for value in self.portfolio_values:
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak * 100
            if drawdown > max_drawdown:
                max_drawdown = drawdown
        
        # Win rate
        profitable_trades = sum(1 for t in self.trade_history 
                                if t['action'] == 'SELL' and t['balance'] > initial_value)
        total_sells = sum(1 for t in self.trade_history if t['action'] == 'SELL')
        win_rate = (profitable_trades / total_sells * 100) if total_sells > 0 else 0
        
        return {
            'initial_value': initial_value,
            'final_value': final_value,
            'total_return_pct': total_return,
            'total_trades': self.total_trades,
            'max_drawdown_pct': max_drawdown,
            'win_rate_pct': win_rate
        }
