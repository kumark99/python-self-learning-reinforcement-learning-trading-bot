# Fine-Tuning Guide for RL Trading Bot

This guide provides comprehensive information on hyperparameter tuning to improve your trading bot's performance.

## Table of Contents

1. [PPO Algorithm Parameters](#1-ppo-algorithm-parameters)
2. [Training Duration](#2-training-duration)
3. [Environment Parameters](#3-environment-parameters)
4. [Reward Shaping](#4-reward-shaping-critical)
5. [Feature Engineering](#5-feature-engineering)
6. [Network Architecture](#6-network-architecture)
7. [Training Commands](#7-training-commands)
8. [Priority Order for Improvements](#8-priority-order-for-improvements)
9. [Troubleshooting Common Issues](#9-troubleshooting-common-issues)

---

## 1. PPO Algorithm Parameters

These parameters are configured in `train.py` and directly affect the learning process:

| Parameter | Default | Recommended Range | Effect |
|-----------|---------|-------------------|--------|
| `learning_rate` | 3e-4 | 1e-5 to 1e-3 | Lower = more stable, Higher = faster learning |
| `n_steps` | 2048 | 512 to 4096 | Steps before update; higher = more stable gradients |
| `batch_size` | 64 | 32 to 256 | Larger = more stable, smaller = faster updates |
| `n_epochs` | 10 | 3 to 30 | PPO update epochs per batch |
| `gamma` | 0.99 | 0.9 to 0.999 | Discount factor; higher = values future rewards more |
| `gae_lambda` | 0.95 | 0.9 to 0.99 | GAE parameter for advantage estimation |
| `clip_range` | 0.2 | 0.1 to 0.3 | PPO clipping; smaller = more conservative updates |
| `ent_coef` | 0.01 | 0.0 to 0.1 | Entropy bonus; higher = more exploration |
| `vf_coef` | 0.5 | 0.25 to 1.0 | Value function coefficient |
| `max_grad_norm` | 0.5 | 0.3 to 1.0 | Gradient clipping for stability |

### Parameter Details

#### Learning Rate (`--lr`)
- **Too high**: Unstable training, erratic behavior
- **Too low**: Slow convergence, may get stuck
- **Start with**: 3e-4, reduce to 1e-4 if unstable

#### Discount Factor (`--gamma`)
- **High (0.99+)**: Agent considers long-term rewards (good for trend following)
- **Low (0.9-0.95)**: Agent focuses on immediate rewards (good for scalping)

#### Entropy Coefficient (`--ent_coef`)
- **High (0.05-0.1)**: More exploration, diverse strategies
- **Low (0.0-0.01)**: More exploitation, may converge to local optima
- **If agent always picks same action**: Increase this

#### GAE Lambda (`--gae_lambda`)
- Controls bias-variance tradeoff in advantage estimation
- **High (0.99)**: Lower bias, higher variance
- **Low (0.9)**: Higher bias, lower variance

---

## 2. Training Duration

| Parameter | Current | Better Results |
|-----------|---------|----------------|
| `timesteps` | 100,000 | 500,000 - 2,000,000 |
| Training data period | 2 years | 3-5 years (`--period 5y`) |
| Training ratio | 0.8 | 0.7-0.85 |

### Rule of Thumb
- **Minimum viable**: 100,000 timesteps
- **Good results**: 500,000 - 1,000,000 timesteps
- **Best results**: 2,000,000+ timesteps (overnight training)

---

## 3. Environment Parameters

| Parameter | Current | Adjustment |
|-----------|---------|------------|
| `initial_balance` | 10,000 | Try 100,000 for more realistic position sizing |
| `transaction_cost` | 0.001 (0.1%) | Increase to 0.002-0.005 for realistic slippage |
| `max_shares` | 100 | Adjust based on typical volume |

---

## 4. Reward Shaping (Critical!)

The reward function is the **most important factor** for training quality. 

### Current Reward (Simple)
```python
reward = current_portfolio_value - previous_portfolio_value
```

### Enhanced Reward Ideas

#### Risk-Adjusted Returns (Sharpe-like)
```python
reward = portfolio_change / (volatility + 1e-8)
```

#### Penalize Excessive Trading
```python
if action != 0:  # If not holding
    reward -= transaction_penalty  # e.g., 0.001
```

#### Reward Winning Trades
```python
if trade_closed and profit > 0:
    reward += profit_bonus  # e.g., 0.1 * profit
```

#### Penalize Drawdowns
```python
if portfolio_value < max_portfolio_value * 0.95:
    reward -= drawdown_penalty  # e.g., 0.05
```

#### Combined Reward Function
```python
def calculate_reward(self):
    # Base reward: portfolio change
    portfolio_change = self.current_value - self.previous_value
    
    # Normalize by initial balance
    base_reward = portfolio_change / self.initial_balance
    
    # Risk penalty (penalize high volatility)
    volatility_penalty = -0.01 * self.recent_volatility
    
    # Trading cost penalty (discourage overtrading)
    trade_penalty = -0.001 if self.last_action != 0 else 0
    
    # Drawdown penalty
    if self.current_value < self.max_value * 0.95:
        drawdown_penalty = -0.05
    else:
        drawdown_penalty = 0
    
    return base_reward + volatility_penalty + trade_penalty + drawdown_penalty
```

---

## 5. Feature Engineering

Better features = Better predictions. Consider adding:

### Technical Indicators to Add
- **ADX (Average Directional Index)**: Trend strength
- **Volume Profile**: VWAP, Volume SMA
- **Momentum**: ROC, Williams %R
- **Volatility**: Historical volatility, Keltner Channels
- **Multiple Timeframes**: Daily + Weekly indicators

### Example: Adding More Features
```python
# In src/indicators.py

def add_advanced_indicators(df):
    # ADX - Trend strength
    df['ADX'] = ta.trend.adx(df['High'], df['Low'], df['Close'])
    
    # Williams %R
    df['Williams_R'] = ta.momentum.williams_r(df['High'], df['Low'], df['Close'])
    
    # Stochastic Oscillator
    df['Stoch_K'] = ta.momentum.stoch(df['High'], df['Low'], df['Close'])
    df['Stoch_D'] = ta.momentum.stoch_signal(df['High'], df['Low'], df['Close'])
    
    # Volume indicators
    df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
    
    # VWAP
    df['VWAP'] = (df['Volume'] * (df['High'] + df['Low'] + df['Close']) / 3).cumsum() / df['Volume'].cumsum()
    
    return df
```

---

## 6. Network Architecture

### Default Architecture
```python
# Default: 2 hidden layers with 64 neurons each
policy_kwargs = None  # Uses default [64, 64]
```

### Larger Network (Recommended for Complex Patterns)
```python
import torch

policy_kwargs = dict(
    net_arch=dict(
        pi=[256, 256, 128],  # Policy network
        vf=[256, 256, 128]   # Value network
    ),
    activation_fn=torch.nn.Tanh
)

model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs, ...)
```

### Network Size Guidelines
| Data Complexity | Recommended Architecture |
|-----------------|-------------------------|
| Simple (5-10 features) | [64, 64] |
| Medium (10-20 features) | [128, 128] |
| Complex (20+ features) | [256, 256, 128] |

---

## 7. Training Commands

### Basic Training
```bash
python train.py --symbol AAPL --timesteps 100000
```

### Conservative (Stable) Training
```bash
python train.py --symbol AAPL --timesteps 500000 \
    --lr 0.0001 \
    --n_steps 4096 \
    --batch_size 128 \
    --gamma 0.99 \
    --ent_coef 0.005
```

### Aggressive (Exploratory) Training
```bash
python train.py --symbol AAPL --timesteps 1000000 \
    --lr 0.0003 \
    --n_steps 2048 \
    --batch_size 64 \
    --ent_coef 0.05 \
    --gamma 0.95
```

### Long-term Focus (Trend Following)
```bash
python train.py --symbol AAPL --timesteps 2000000 \
    --gamma 0.995 \
    --lr 0.00005 \
    --n_steps 4096 \
    --gae_lambda 0.98
```

### High-Frequency Style (Short-term)
```bash
python train.py --symbol AAPL --timesteps 1000000 \
    --gamma 0.9 \
    --lr 0.0003 \
    --n_steps 1024 \
    --batch_size 32
```

### Production Training (Best Quality)
```bash
python train.py --symbol AAPL --timesteps 2000000 \
    --lr 0.0001 \
    --n_steps 4096 \
    --batch_size 256 \
    --n_epochs 15 \
    --gamma 0.99 \
    --gae_lambda 0.95 \
    --ent_coef 0.01 \
    --clip_range 0.2 \
    --period 5y \
    --net_arch large
```

---

## 8. Priority Order for Improvements

### 🔴 High Priority (Biggest Impact)
1. **More training data** - Use 3-5 years instead of 1-2 years (`--period 5y`)
2. **More timesteps** - 500K-2M instead of 100K
3. **Better reward function** - Risk-adjusted, penalize overtrading

### 🟠 Medium Priority
4. **Lower learning rate** - 1e-4 or 5e-5 for stability
5. **Larger network** - [256, 256] instead of [64, 64]
6. **More features** - Add ADX, volume indicators

### 🟡 Lower Priority
7. **Tune exploration** - Entropy coefficient
8. **Batch size** - Increase for stability
9. **Gradient clipping** - Adjust max_grad_norm

---

## 9. Troubleshooting Common Issues

### Agent Always Picks Same Action (e.g., Always Hold)
**Solutions:**
- Increase `ent_coef` to 0.05-0.1
- Check if reward function is too sparse
- Ensure features are properly normalized
- Train for more timesteps

### Unstable Training (Reward Fluctuates Wildly)
**Solutions:**
- Decrease learning rate (try 1e-4 or 5e-5)
- Increase batch size
- Decrease clip_range to 0.1
- Increase n_steps

### Agent Overtrading
**Solutions:**
- Add transaction cost penalty in reward
- Increase transaction_fee_percent
- Decrease ent_coef

### Training Takes Too Long
**Solutions:**
- Reduce n_steps (minimum 512)
- Reduce n_epochs (minimum 3)
- Use smaller network architecture
- Use fewer timesteps for initial experiments

### Agent Loses Money in Backtesting
**Solutions:**
- Train for longer (more timesteps)
- Use more historical data
- Improve reward function with risk penalties
- Add stop-loss logic in environment
- Check for data leakage or look-ahead bias

---

## Example: Full Training Pipeline

```bash
# 1. Start with quick experiment
python train.py --symbol AAPL --timesteps 50000 --lr 0.0003

# 2. If promising, increase training
python train.py --symbol AAPL --timesteps 500000 --lr 0.0001

# 3. Full production training
python train.py --symbol AAPL --timesteps 2000000 \
    --lr 0.0001 --n_steps 4096 --batch_size 256 \
    --period 5y --net_arch large

# 4. Backtest the model
python backtest.py --model models/ppo_trader_AAPL.zip --symbol AAPL

# 5. If results are good, proceed to paper trading
```

---

## Quick Reference Card

| Goal | Parameter | Change |
|------|-----------|--------|
| More exploration | `--ent_coef` | Increase (0.05) |
| More stable | `--lr` | Decrease (1e-4) |
| Longer-term focus | `--gamma` | Increase (0.995) |
| Less overtrading | `--ent_coef` | Decrease (0.001) |
| Better gradients | `--n_steps` | Increase (4096) |
| Faster training | `--batch_size` | Decrease (32) |
| More stable training | `--batch_size` | Increase (256) |

---

## Notes

- Always start with smaller experiments before long training runs
- Monitor TensorBoard logs: `tensorboard --logdir=logs/`
- Save checkpoints frequently (automatic with current setup)
- Test on out-of-sample data before live trading
- The best hyperparameters depend on your specific stock and market conditions
