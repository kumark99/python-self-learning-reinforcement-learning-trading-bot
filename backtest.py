"""
Backtesting Script for the RL Trading Bot
Load a trained model and evaluate it against Buy-and-Hold strategy.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from src.data_loader import prepare_training_data, get_feature_columns
from src.envs.trading_env import TradingEnv


def backtest(
    model_path: str,
    symbol: str = "AAPL",
    initial_balance: float = 10000.0,
    use_test_data: bool = True,
    render_steps: bool = False
):
    """
    Backtest a trained model and compare against Buy-and-Hold strategy.
    
    Args:
        model_path: Path to the trained model (.zip file)
        symbol: Stock ticker symbol
        initial_balance: Starting balance
        use_test_data: If True, use test split; if False, use full data
        render_steps: If True, print each step
    
    Returns:
        Dictionary with backtest results
    """
    print("=" * 60)
    print("RL Trading Bot - Backtesting")
    print("=" * 60)
    
    # Load data
    print(f"\n1. Loading data for {symbol}...")
    train_df, test_df = prepare_training_data(symbol=symbol, period="2y", train_ratio=0.8)
    
    df = test_df if use_test_data else pd.concat([train_df, test_df], ignore_index=True)
    data_type = "Test Data" if use_test_data else "Full Data"
    print(f"   Using: {data_type} ({len(df)} samples)")
    
    # Load model
    print(f"\n2. Loading model from: {model_path}")
    model = PPO.load(model_path)
    
    # Create environment
    env = TradingEnv(
        df=df,
        initial_balance=initial_balance,
        feature_columns=get_feature_columns(),
        render_mode='human' if render_steps else None
    )
    
    # Run backtest
    print("\n3. Running backtest...")
    print("-" * 60)
    
    obs, _ = env.reset()
    
    actions_taken = []
    prices = []
    
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        actions_taken.append(action)
        prices.append(info['current_price'])
        
        if terminated or truncated:
            break
    
    # Get RL bot statistics
    bot_stats = env.get_portfolio_stats()
    
    # Calculate Buy-and-Hold performance
    print("\n4. Calculating Buy-and-Hold benchmark...")
    initial_price = df['close'].iloc[0]
    final_price = df['close'].iloc[-1]
    shares_bought = int(initial_balance / initial_price)
    bnh_final_value = shares_bought * final_price + (initial_balance - shares_bought * initial_price)
    bnh_return = (bnh_final_value - initial_balance) / initial_balance * 100
    
    # Print results
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    
    print(f"\n{'Metric':<25} {'RL Bot':>15} {'Buy & Hold':>15}")
    print("-" * 55)
    print(f"{'Initial Balance':<25} ${initial_balance:>14,.2f} ${initial_balance:>14,.2f}")
    print(f"{'Final Value':<25} ${bot_stats['final_value']:>14,.2f} ${bnh_final_value:>14,.2f}")
    print(f"{'Total Return':<25} {bot_stats['total_return_pct']:>14.2f}% {bnh_return:>14.2f}%")
    print(f"{'Total Trades':<25} {bot_stats['total_trades']:>15} {'1':>15}")
    print(f"{'Max Drawdown':<25} {bot_stats['max_drawdown_pct']:>14.2f}% {'-':>15}")
    
    # Determine winner
    print("\n" + "-" * 55)
    if bot_stats['total_return_pct'] > bnh_return:
        diff = bot_stats['total_return_pct'] - bnh_return
        print(f"🤖 RL Bot WINS by {diff:.2f}%!")
    elif bot_stats['total_return_pct'] < bnh_return:
        diff = bnh_return - bot_stats['total_return_pct']
        print(f"📈 Buy & Hold WINS by {diff:.2f}%")
    else:
        print("🤝 It's a TIE!")
    
    print("=" * 60)
    
    # Generate visualization
    print("\n5. Generating performance chart...")
    _plot_results(
        df, 
        env.portfolio_values, 
        env.trade_history, 
        initial_balance, 
        symbol
    )
    
    return {
        'bot_stats': bot_stats,
        'bnh_return': bnh_return,
        'bnh_final_value': bnh_final_value,
        'trade_history': env.trade_history,
        'portfolio_values': env.portfolio_values
    }


def _plot_results(df, portfolio_values, trade_history, initial_balance, symbol):
    """Generate and save performance visualization."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    
    # Adjust portfolio values length to match dataframe
    pv = portfolio_values[:len(df)]
    dates = df['date'].values[:len(pv)]
    
    # Calculate Buy-and-Hold values
    initial_price = df['close'].iloc[0]
    shares_bought = int(initial_balance / initial_price)
    remaining_cash = initial_balance - shares_bought * initial_price
    bnh_values = df['close'].values[:len(pv)] * shares_bought + remaining_cash
    
    # Plot 1: Portfolio Value Comparison
    ax1 = axes[0]
    ax1.plot(dates, pv, label='RL Bot', color='blue', linewidth=2)
    ax1.plot(dates, bnh_values, label='Buy & Hold', color='orange', linewidth=2, alpha=0.7)
    ax1.axhline(y=initial_balance, color='gray', linestyle='--', alpha=0.5, label='Initial Balance')
    ax1.set_ylabel('Portfolio Value ($)')
    ax1.set_title(f'RL Trading Bot vs Buy & Hold - {symbol}')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Stock Price with Buy/Sell markers
    ax2 = axes[1]
    ax2.plot(dates, df['close'].values[:len(pv)], label='Stock Price', color='black', linewidth=1)
    
    # Mark buy and sell points
    for trade in trade_history:
        if trade['step'] < len(dates):
            if trade['action'] == 'BUY':
                ax2.scatter(dates[trade['step']], trade['price'], 
                           color='green', marker='^', s=100, zorder=5, label='_nolegend_')
            else:  # SELL
                ax2.scatter(dates[trade['step']], trade['price'], 
                           color='red', marker='v', s=100, zorder=5, label='_nolegend_')
    
    # Add legend for markers
    ax2.scatter([], [], color='green', marker='^', s=100, label='Buy')
    ax2.scatter([], [], color='red', marker='v', s=100, label='Sell')
    ax2.set_ylabel('Stock Price ($)')
    ax2.set_title('Trading Signals')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Cumulative Returns
    ax3 = axes[2]
    bot_returns = [(v - initial_balance) / initial_balance * 100 for v in pv]
    bnh_returns = [(v - initial_balance) / initial_balance * 100 for v in bnh_values]
    
    ax3.fill_between(dates, bot_returns, alpha=0.3, color='blue', label='RL Bot')
    ax3.fill_between(dates, bnh_returns, alpha=0.3, color='orange', label='Buy & Hold')
    ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax3.set_ylabel('Return (%)')
    ax3.set_xlabel('Date')
    ax3.set_title('Cumulative Returns')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs('results', exist_ok=True)
    plot_path = f'results/backtest_{symbol}.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"   Chart saved to: {plot_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Backtest the RL Trading Bot")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model (.zip)")
    parser.add_argument("--symbol", type=str, default="AAPL", help="Stock ticker symbol")
    parser.add_argument("--balance", type=float, default=10000.0, help="Initial balance")
    parser.add_argument("--full-data", action="store_true", help="Use full data instead of test split")
    parser.add_argument("--render", action="store_true", help="Print each trading step")
    
    args = parser.parse_args()
    
    backtest(
        model_path=args.model,
        symbol=args.symbol,
        initial_balance=args.balance,
        use_test_data=not args.full_data,
        render_steps=args.render
    )


if __name__ == "__main__":
    main()
