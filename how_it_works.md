# How the RL Trading Bot Works

## Overview

This is a **self-learning trading bot** that uses **Reinforcement Learning (RL)** to learn how to trade stocks. The key concept is simple:

- **Make profit → Get rewarded (positive feedback)**
- **Make loss → Get punished (negative feedback)**

Over thousands of training iterations, the bot learns which actions lead to profits and which lead to losses.

---

## Core Components

### 1. Data Layer (`src/data_loader.py`)
Fetches historical stock data (Open, High, Low, Close, Volume) from Yahoo Finance using `yfinance`.

### 2. Feature Engineering (`src/indicators.py`)
Calculates technical indicators that serve as the bot's "eyes" to understand market conditions:
- **SMA (20, 50)** - Trend direction
- **RSI** - Overbought/oversold conditions
- **MACD** - Momentum
- **Bollinger Bands** - Volatility
- **ATR** - Price volatility

### 3. Trading Environment (`src/envs/trading_env.py`)
A custom Gymnasium environment that simulates trading:

```
┌─────────────────────────────────────────────────────────────┐
│                    TRADING ENVIRONMENT                       │
├─────────────────────────────────────────────────────────────┤
│  Observation (What the bot sees):                           │
│    • Technical indicators (RSI, MACD, SMA, etc.)            │
│    • Account state (balance, shares held, unrealized PnL)   │
├─────────────────────────────────────────────────────────────┤
│  Actions (What the bot can do):                             │
│    • 0 = HOLD (do nothing)                                  │
│    • 1 = BUY (invest all cash)                              │
│    • 2 = SELL (liquidate all shares)                        │
├─────────────────────────────────────────────────────────────┤
│  Reward (Feedback to the bot):                              │
│    Reward = Current_Portfolio_Value - Previous_Portfolio_Value │
│    • Positive if portfolio grew (PROFIT)                    │
│    • Negative if portfolio shrank (LOSS)                    │
└─────────────────────────────────────────────────────────────┘
```

### 4. Training (`train.py`)
Uses **PPO (Proximal Policy Optimization)** algorithm from Stable-Baselines3:

```
Training Loop (100,000+ steps):
┌──────────────────────────────────────────────────────────┐
│  1. Bot observes market state (indicators + account)     │
│  2. Bot decides: BUY, SELL, or HOLD                      │
│  3. Environment executes action, calculates new value    │
│  4. Bot receives reward (profit = +, loss = -)           │
│  5. Bot updates its decision-making policy               │
│  6. Repeat until end of data                             │
└──────────────────────────────────────────────────────────┘
```

### 5. Backtesting (`backtest.py`)
Tests the trained model on unseen data and compares against a simple "Buy and Hold" strategy.

---

## The Learning Process

```
Episode 1:    Bot makes random decisions → Loses money → Learns "that was bad"
Episode 100:  Bot starts recognizing patterns → Some profits → Learns "that was good"
Episode 1000: Bot refines strategy → Consistent decisions → Better returns
```

The **neural network** inside PPO gradually adjusts its weights to maximize cumulative rewards (profits).

---

## Example Flow

```
Day 1:  Price=$150, RSI=25 (oversold) → Bot sees opportunity → BUYS
Day 5:  Price=$160, RSI=72 (overbought) → Bot detects peak → SELLS
        Profit: ($160-$150) × shares = +$reward
        
Day 10: Price=$155, RSI=45 → Bot waits → HOLDS
Day 15: Price=$145 → Bot didn't buy the dip → No loss, no reward
```

---

## Why This Approach?

| Traditional Trading | RL Trading Bot |
|---------------------|----------------|
| Fixed rules (if RSI < 30, buy) | Learns optimal rules from data |
| Can't adapt to new patterns | Continuously improves |
| Human bias | Data-driven decisions |

---

## Technical Details

### Reward Function

The reward is calculated at each step as:

```
Reward = (Balance + Shares × Current_Price) - Previous_Portfolio_Value
```

This means:
- If the portfolio value **increased** → Positive reward (encourages this behavior)
- If the portfolio value **decreased** → Negative reward (discourages this behavior)

### Observation Space

The bot observes 13 features at each step:
1. Close price
2. Volume
3. SMA (20-day)
4. SMA (50-day)
5. RSI (14-day)
6. MACD line
7. MACD signal line
8. Bollinger Band upper
9. Bollinger Band lower
10. ATR (Average True Range)
11. Balance ratio (current balance / initial balance)
12. Shares ratio (shares value / initial balance)
13. Unrealized PnL ratio

### PPO Algorithm

PPO (Proximal Policy Optimization) is chosen because:
- **Stable training** - Doesn't make drastic policy changes
- **Sample efficient** - Learns effectively from limited data
- **Works well with continuous state spaces** - Perfect for financial indicators

### Training Parameters

| Parameter | Default Value | Purpose |
|-----------|---------------|---------|
| Learning Rate | 0.0003 | How fast the bot learns |
| N Steps | 2048 | Steps before each policy update |
| Batch Size | 64 | Samples per gradient update |
| N Epochs | 10 | Times to iterate over each batch |
| Gamma | 0.99 | Discount factor for future rewards |
| Clip Range | 0.2 | PPO clipping for stability |

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                         TRAINING PIPELINE                            │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│  DATA LAYER                                                          │
│  ┌─────────────┐    ┌──────────────┐    ┌───────────────┐          │
│  │  yfinance   │───▶│  Raw OHLCV   │───▶│  Indicators   │          │
│  │  (API)      │    │  Data        │    │  (RSI, MACD)  │          │
│  └─────────────┘    └──────────────┘    └───────────────┘          │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│  ENVIRONMENT LAYER                                                   │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  TradingEnv (Gymnasium)                                      │   │
│  │  • Simulates market                                          │   │
│  │  • Tracks portfolio                                          │   │
│  │  • Calculates rewards                                        │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│  AGENT LAYER                                                         │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  PPO Agent (Stable-Baselines3)                               │   │
│  │  • Neural Network Policy                                     │   │
│  │  • Learns from rewards                                       │   │
│  │  • Outputs: BUY / SELL / HOLD                               │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│  OUTPUT                                                              │
│  • Trained model (.zip file)                                        │
│  • Backtest results & charts                                        │
│  • Performance comparison vs Buy-and-Hold                           │
└─────────────────────────────────────────────────────────────────────┘
```
