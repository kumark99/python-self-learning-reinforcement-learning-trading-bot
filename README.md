# Python RL Trading Bot

A self-learning reinforcement learning trading bot that learns to trade stocks using a reward-based system. The bot receives **positive rewards for profits** and **negative rewards (punishment) for losses**, enabling it to learn optimal trading strategies over time.

## Overview

This project implements a custom trading environment compatible with Gymnasium and uses the PPO (Proximal Policy Optimization) algorithm from Stable-Baselines3 to train an agent that can make buy, sell, or hold decisions.

### Key Features

- **Self-Learning System**: The agent learns from its own trading experiences
- **Reward-Based Learning**:
  - Profit → Positive Reward (Encouragement)
  - Loss → Negative Reward (Punishment)
- **Technical Indicators**: Uses RSI, MACD, Bollinger Bands, SMA, and ATR as features
- **Backtesting**: Compare performance against Buy-and-Hold strategy
- **Visualization**: Generate charts showing trading signals and returns
- **Fully Configurable**: All hyperparameters tunable via command line
- **Live Trading Ready**: Zerodha Kite integration for NSE/BSE markets

## Project Structure

```
python-reinforcemnt-learn-trade-bot/
├── data/
│   ├── raw/                 # Raw data from sources
│   └── processed/           # Processed data with indicators
├── models/                  # Saved trained models
├── logs/                    # TensorBoard training logs
├── results/                 # Backtest charts and results
├── src/
│   ├── __init__.py
│   ├── envs/
│   │   ├── __init__.py
│   │   └── trading_env.py   # Custom Gymnasium trading environment
│   ├── data_loader.py       # Data fetching and preprocessing
│   └── indicators.py        # Technical indicator calculations
├── zerodha/                 # Zerodha Kite live trading module
│   ├── __init__.py
│   ├── config.py            # Configuration management
│   ├── token_generator.py   # Daily OAuth token generator
│   ├── live_trader.py       # Live trading implementation
│   ├── trade.py             # CLI entry point
│   └── utils.py             # Helper functions
├── train.py                 # Training script (fully configurable)
├── backtest.py              # Backtesting and visualization
├── requirements.txt         # Python dependencies
├── finetuning_guide.md      # Hyperparameter tuning guide
├── how_it_works.md          # Detailed explanation of the system
├── Live_Trade_Instructions.md    # Alpaca live trading guide
├── Zerodha_Live_Trading.md  # Zerodha live trading guide
└── README.md                # This file
```

## Installation

1. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training the Bot

Train the RL agent on historical stock data:

```bash
# View all available options
python train.py --help

# Basic training with default settings
python train.py --symbol AAPL --timesteps 100000

# Conservative (stable) training
python train.py --symbol AAPL --timesteps 500000 --lr 0.0001 --n_steps 4096 --batch_size 128

# Aggressive (exploratory) training
python train.py --symbol AAPL --timesteps 1000000 --ent_coef 0.05 --gamma 0.95

# Long-term focus (trend following)
python train.py --symbol AAPL --timesteps 2000000 --gamma 0.995 --lr 0.00005 --gae_lambda 0.98

# Production quality training
python train.py --symbol AAPL --timesteps 2000000 \
    --lr 0.0001 \
    --n_steps 4096 \
    --batch_size 256 \
    --period 5y \
    --net_arch large

# High-frequency style (short-term)
python train.py --symbol AAPL --timesteps 1000000 --gamma 0.9 --n_steps 1024 --batch_size 32
```

### Training Arguments

#### Basic Parameters
| Argument | Default | Description |
|----------|---------|-------------|
| `--symbol`, `-s` | AAPL | Stock ticker symbol |
| `--timesteps`, `-t` | 100000 | Total training timesteps |
| `--balance` | 10000 | Initial balance ($) |
| `--name` | auto | Model name for saving |

#### PPO Core Parameters
| Argument | Default | Description |
|----------|---------|-------------|
| `--lr` | 0.0003 | Learning rate |
| `--n_steps` | 2048 | Steps per update |
| `--batch_size` | 64 | Minibatch size |
| `--n_epochs` | 10 | Epochs per update |

#### PPO Advanced Parameters
| Argument | Default | Description |
|----------|---------|-------------|
| `--gamma` | 0.99 | Discount factor (higher = long-term focus) |
| `--gae_lambda` | 0.95 | GAE lambda for advantage estimation |
| `--clip_range` | 0.2 | PPO clip range |
| `--ent_coef` | 0.01 | Entropy coefficient (higher = more exploration) |
| `--vf_coef` | 0.5 | Value function coefficient |
| `--max_grad_norm` | 0.5 | Gradient clipping |

#### Data Parameters
| Argument | Default | Description |
|----------|---------|-------------|
| `--period` | 2y | Data period (1y, 2y, 5y, 10y, max) |
| `--train_ratio` | 0.8 | Train/test split ratio |
| `--transaction_fee` | 0.001 | Transaction fee (0.1%) |

#### Network Architecture
| Argument | Options | Description |
|----------|---------|-------------|
| `--net_arch` | small, medium, large, xlarge | Neural network size preset |

- **small**: [64, 64] - Fast training, simple patterns
- **medium**: [128, 128] - Balanced
- **large**: [256, 256, 128] - Complex patterns (recommended)
- **xlarge**: [512, 256, 128] - Maximum capacity

### Backtesting

Evaluate a trained model against the Buy-and-Hold strategy:

```bash
# Basic backtest
python backtest.py --model models/ppo_trading_AAPL_final.zip

# Custom backtest
python backtest.py --model models/my_model.zip --symbol AAPL --balance 10000

# Show each trading step
python backtest.py --model models/my_model.zip --render
```

**Backtest Arguments**:
| Argument | Description |
|----------|-------------|
| `--model` | Path to trained model (.zip) |
| `--symbol` | Stock ticker symbol |
| `--balance` | Initial balance ($) |
| `--full-data` | Use full dataset instead of test split |
| `--render` | Print each trading step |

### Monitor Training with TensorBoard

```bash
tensorboard --logdir=logs/
```

## Live Trading

### Zerodha Kite (India - NSE/BSE)

```bash
# 1. Set credentials
export KITE_API_KEY='your_api_key'
export KITE_API_SECRET='your_api_secret'

# 2. Generate daily token
python zerodha/token_generator.py

# 3. Start live trading
python zerodha/trade.py --symbol RELIANCE --model models/ppo_trader_RELIANCE.zip
```

See `Zerodha_Live_Trading.md` for detailed instructions.

### Alpaca (US Markets)

See `Live_Trade_Instructions.md` for Alpaca integration with paper trading support.

## How It Works

### Live Trading Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           LIVE TRADING LOOP                                  │
└─────────────────────────────────────────────────────────────────────────────┘

    ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
    │   Market     │     │   Trained    │     │   Broker     │
    │    Data      │────▶│   RL Model   │────▶│    API       │
    │  (Real-time) │     │  (PPO Agent) │     │  (Zerodha)   │
    └──────────────┘     └──────────────┘     └──────────────┘
           │                    │                    │
           ▼                    ▼                    ▼
    ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
    │ • Price      │     │ • Analyzes   │     │ • Places     │
    │ • Volume     │     │   features   │     │   orders     │
    │ • OHLCV      │     │ • Predicts   │     │ • Manages    │
    │              │     │   action     │     │   positions  │
    └──────────────┘     └──────────────┘     └──────────────┘
```

### Step-by-Step Live Trading Process

Every trading interval (e.g., every 1-5 minutes):

| Step | Action | Description |
|------|--------|-------------|
| 1 | **Fetch Data** | Get last 60 days historical + current live price |
| 2 | **Calculate Indicators** | RSI, MACD, SMA, Bollinger Bands, ATR |
| 3 | **Prepare Observation** | Normalize features + add account state |
| 4 | **Model Prediction** | Feed to PPO model → Get action (0/1/2) |
| 5 | **Execute Action** | BUY, SELL, or HOLD based on prediction |
| 6 | **Risk Management** | Check stop-loss, enforce position limits |
| 7 | **Wait & Repeat** | Sleep for interval, then repeat |

### What the Model "Sees"

| Feature | Description |
|---------|-------------|
| Close_norm | Normalized closing price |
| Volume_norm | Normalized volume |
| SMA_20_norm | 20-day moving average |
| SMA_50_norm | 50-day moving average |
| RSI_norm | Relative Strength Index |
| MACD_norm | MACD indicator |
| MACD_Signal_norm | MACD signal line |
| BB_Upper_norm | Bollinger upper band |
| BB_Lower_norm | Bollinger lower band |
| ATR_norm | Average True Range |
| Balance_ratio | Cash / Initial balance |
| Position | Has shares? (0 or 1) |
| Unrealized_PnL | Current profit/loss ratio |

### Reward System

The agent uses a **step-based reward function**:

```
Reward = Current_Portfolio_Value - Previous_Portfolio_Value
```

- **Positive Reward**: When portfolio value increases (profit)
- **Negative Reward**: When portfolio value decreases (loss)
- **Transaction Fees**: 0.1% per trade (prevents excessive trading)

### Action Space

| Action | Description |
|--------|-------------|
| 0 | Hold (do nothing) |
| 1 | Buy (invest all available cash) |
| 2 | Sell (liquidate all positions) |

### Algorithm

Uses **PPO (Proximal Policy Optimization)** because:
- Stable training with continuous state spaces
- Good balance between exploration and exploitation
- Handles the sequential decision-making nature of trading well

## Advantages of RL Trading Bot

### 1. Emotion-Free Trading

| Human Trader | RL Bot |
|-------------|--------|
| Fear of losses | No emotions |
| Greed for profits | Consistent decisions |
| FOMO (Fear of missing out) | Follows learned patterns |
| Panic selling | Executes systematically |

### 2. Pattern Recognition
- Analyzes **13+ features simultaneously**
- Recognizes complex **non-linear patterns**
- Processes **thousands of scenarios** during training
- Learns from **years of historical data**

### 3. 24/7 Consistency

| Aspect | Human | RL Bot |
|--------|-------|--------|
| Attention span | Limited | Unlimited |
| Fatigue | Yes | No |
| Speed | Seconds | Milliseconds |
| Consistency | Variable | High |

### 4. Built-in Risk Management
- **Stop-loss** automatically enforced
- **Position sizing** calculated per trade
- **No overtrading** (transaction costs penalized)

### 5. Comparison: RL Bot vs Traditional Methods

| Aspect | Rule-Based Bot | RL Trading Bot | Human Trader |
|--------|---------------|----------------|--------------|
| Adaptability | Low (fixed) | High (learns) | Medium |
| Complexity | Low | High | Medium |
| Emotion | None | None | High |
| Speed | Fast | Fast | Slow |
| Consistency | High | High | Variable |

## When RL Bot Works Best

✅ **Good Scenarios:**
- Trending markets with clear patterns
- High liquidity stocks
- Sufficient historical data available

❌ **Challenging Scenarios:**
- Highly volatile/news-driven markets
- Low liquidity stocks
- Black swan events

## Hyperparameter Tuning

See `finetuning_guide.md` for a comprehensive guide on:
- Parameter explanations and recommended ranges
- Reward shaping strategies
- Network architecture selection
- Troubleshooting common issues

### Quick Tuning Reference

| Goal | Parameter | Change |
|------|-----------|--------|
| More exploration | `--ent_coef` | Increase (0.05) |
| More stable training | `--lr` | Decrease (1e-4) |
| Long-term focus | `--gamma` | Increase (0.995) |
| Less overtrading | `--ent_coef` | Decrease (0.001) |
| Better gradients | `--n_steps` | Increase (4096) |
| Faster training | `--batch_size` | Decrease (32) |

## Technical Details

### Libraries Used

| Library | Purpose |
|---------|---------|
| `stable-baselines3` | RL algorithm implementations (PPO) |
| `gymnasium` | Custom environment framework |
| `yfinance` | Historical stock data |
| `pandas` | Data manipulation |
| `ta` | Technical indicators |
| `matplotlib` | Visualization |
| `kiteconnect` | Zerodha live trading |
| `flask` | Token generation server |

### Custom Environment

The `TradingEnv` class (`src/envs/trading_env.py`) implements:
- `reset()`: Initialize/reset the environment
- `step(action)`: Execute action and return (observation, reward, done, info)
- Proper handling of buying, selling, and portfolio tracking

## Example Output

```
============================================================
RL Trading Bot - Training
============================================================

1. Loading data for AAPL...
   Data period: 2y
   Train/Test ratio: 0.8
Data loaded for AAPL
  Total samples: 450
  Training samples: 360
  Testing samples: 90

2. Creating training environment...
   Initial balance: $10,000.00
   Transaction fee: 0.10%

3. Initializing PPO model...
   Learning Rate: 0.0003
   Steps per Update: 2048
   Batch Size: 64
   Epochs per Update: 10
   Gamma (discount): 0.99
   GAE Lambda: 0.95
   Clip Range: 0.2
   Entropy Coef: 0.01
   Value Function Coef: 0.5
   Max Grad Norm: 0.5

4. Training for 100,000 timesteps...
   This may take a while. The agent is learning from its mistakes!

------------------------------------------------------------
Test Results:
   Initial Balance: $10,000.00
   Final Balance:   $11,234.56
   Total Return:    +12.35%
   Total Trades:    45
   Max Drawdown:    8.23%
============================================================
```

## Documentation

| Document | Description |
|----------|-------------|
| `README.md` | This file - quick start guide |
| `finetuning_guide.md` | Comprehensive hyperparameter tuning guide |
| `how_it_works.md` | Detailed explanation of the RL system |
| `Live_Trade_Instructions.md` | Alpaca (US) live trading guide |
| `Zerodha_Live_Trading.md` | Zerodha (India) live trading guide |

## Recommended Live Trading Workflow

```bash
# 1. Train with extensive data
python train.py --symbol RELIANCE --timesteps 2000000 --period 5y --net_arch large

# 2. Backtest thoroughly
python backtest.py --model models/best_model.zip --symbol RELIANCE

# 3. If backtest is good (beats Buy & Hold), start live
python zerodha/trade.py --symbol RELIANCE --model models/best_model.zip

# 4. Monitor and retrain monthly
# - Check performance weekly
# - Retrain if performance degrades
# - Always keep stop-loss active
```

## Risks & Limitations

| Risk | Description | Mitigation |
|------|-------------|------------|
| **Overfitting** | Model memorizes past, fails on new data | Use more training data |
| **Regime Change** | Market conditions change (bull→bear) | Retrain periodically |
| **Black Swan** | Unprecedented events | Stop-loss, position limits |
| **Technical Failures** | API errors, network issues | Error handling, monitoring |
| **Slippage** | Actual price differs from expected | Use limit orders |

## Disclaimer

⚠️ **This is an educational project for learning reinforcement learning concepts.**

- Not intended for real trading without thorough testing
- Past performance does not guarantee future results
- Always do your own research before making investment decisions
- Start with paper trading before using real money
- The bot is only as good as its training - poor training = poor live performance

## License

MIT License - Feel free to use and modify for learning purposes.
