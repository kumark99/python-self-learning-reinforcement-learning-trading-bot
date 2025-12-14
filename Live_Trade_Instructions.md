# Live Trading Instructions

> ⚠️ **WARNING**: Live trading involves real money and significant risk. This is for educational purposes only. Never trade with money you cannot afford to lose.

---

## Current State vs Live Trading

| Current (Paper Trading) | Live Trading Required |
|------------------------|----------------------|
| Historical data from yfinance | Real-time market data feed |
| Simulated portfolio | Real brokerage account |
| No actual orders | API to execute real orders |
| No risk | Real financial risk |

---

## Steps to Enable Live Trading

### Step 1: Choose a Broker with API Access

| Broker | API | Commission | Best For |
|--------|-----|------------|----------|
| **Alpaca** | Free REST API | $0 | Beginners, US stocks |
| **Interactive Brokers** | TWS API | Low | Professional, global |
| **TD Ameritrade** | thinkorswim API | $0 | US traders |
| **Zerodha (India)** | Kite Connect | ₹2000/month | Indian markets |

### Step 2: Get Real-Time Data Feed

Replace yfinance with a real-time data source:

```python
# Option A: Alpaca (free)
from alpaca_trade_api import REST
api = REST(key_id, secret_key)
bars = api.get_bars("AAPL", "1Min", limit=100)

# Option B: WebSocket for streaming
from alpaca_trade_api.stream import Stream
stream = Stream(key_id, secret_key)
```

### Step 3: Implement Order Execution

```python
# Example with Alpaca
def execute_trade(action, symbol, quantity):
    if action == 1:  # BUY
        api.submit_order(
            symbol=symbol,
            qty=quantity,
            side='buy',
            type='market',
            time_in_force='day'
        )
    elif action == 2:  # SELL
        api.submit_order(
            symbol=symbol,
            qty=quantity,
            side='sell',
            type='market',
            time_in_force='day'
        )
```

### Step 4: Create a Live Trading Loop

```python
import time
from stable_baselines3 import PPO

# Load trained model
model = PPO.load("models/ppo_trading_AAPL_final.zip")

# Live trading loop
while market_is_open():
    # 1. Get real-time data
    current_data = get_live_market_data()
    
    # 2. Calculate indicators
    observation = calculate_indicators(current_data)
    
    # 3. Get model prediction
    action, _ = model.predict(observation, deterministic=True)
    
    # 4. Execute trade
    if action != 0:  # Not HOLD
        execute_trade(action, symbol="AAPL", quantity=10)
    
    # 5. Wait for next interval
    time.sleep(60)  # Check every minute
```

### Step 5: Add Safety Mechanisms

```python
# Risk management
MAX_POSITION_SIZE = 1000  # Max dollars per trade
STOP_LOSS_PCT = 0.02      # 2% stop loss
MAX_DAILY_LOSS = 500      # Stop trading if down $500

def check_risk_limits(portfolio_value, daily_pnl):
    if daily_pnl < -MAX_DAILY_LOSS:
        liquidate_all_positions()
        send_alert("Daily loss limit hit!")
        return False
    return True
```

### Step 6: Paper Trade First!

Most brokers offer paper trading environments:

```python
# Alpaca paper trading (use paper API URL)
api = REST(key_id, secret_key, base_url='https://paper-api.alpaca.markets')
```

---

## Architecture for Live Trading

```
┌─────────────────────────────────────────────────────────────┐
│                    LIVE TRADING SYSTEM                       │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │ Real-Time    │───▶│ Trained RL   │───▶│ Broker API   │  │
│  │ Data Feed    │    │ Model        │    │ (Alpaca)     │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│         │                   │                   │           │
│         ▼                   ▼                   ▼           │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │ Indicators   │    │ BUY/SELL/    │    │ Real Orders  │  │
│  │ Calculator   │    │ HOLD Decision│    │ Executed     │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ RISK MANAGEMENT                                       │  │
│  │ • Stop Loss    • Position Limits    • Daily Loss Cap │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Checklist Before Going Live

- [ ] Model thoroughly backtested with good results
- [ ] Paper traded for at least 1-3 months
- [ ] Risk management implemented (stop loss, position sizing)
- [ ] Error handling for API failures
- [ ] Logging for all trades
- [ ] Alerts/notifications set up
- [ ] Start with small capital you can afford to lose
- [ ] Understand tax implications

---

## Recommended Next Steps

1. **Sign up for Alpaca** (free paper trading account)
2. **Create `live_trade.py`** with the architecture above
3. **Paper trade for 1+ month** to validate performance
4. **Start small** ($100-500) if results are good

---

## Sample Live Trade Script Structure

```python
"""
live_trade.py - Live Trading Script Template
"""

import os
import time
import logging
from datetime import datetime
from stable_baselines3 import PPO
from alpaca_trade_api import REST

# Configuration
ALPACA_KEY = os.environ.get('ALPACA_API_KEY')
ALPACA_SECRET = os.environ.get('ALPACA_SECRET_KEY')
PAPER_TRADING = True  # Set to False for real trading

# Initialize
if PAPER_TRADING:
    BASE_URL = 'https://paper-api.alpaca.markets'
else:
    BASE_URL = 'https://api.alpaca.markets'

api = REST(ALPACA_KEY, ALPACA_SECRET, base_url=BASE_URL)
model = PPO.load("models/ppo_trading_AAPL_final.zip")

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    logger.info("Starting live trading bot...")
    
    while True:
        try:
            # Check if market is open
            clock = api.get_clock()
            if not clock.is_open:
                logger.info("Market is closed. Waiting...")
                time.sleep(60)
                continue
            
            # Get current position
            # Get latest data
            # Calculate observation
            # Predict action
            # Execute if needed
            
            time.sleep(60)  # Wait 1 minute
            
        except Exception as e:
            logger.error(f"Error: {e}")
            time.sleep(60)

if __name__ == "__main__":
    main()
```

---

## Important Disclaimers

1. **No Guarantees**: Past backtesting performance does not guarantee future results
2. **Market Risk**: You can lose all your invested capital
3. **Technical Risk**: API failures, connectivity issues can cause unexpected losses
4. **Regulatory**: Ensure you comply with all trading regulations in your jurisdiction
5. **Tax**: Keep records of all trades for tax reporting purposes

---

## Resources

- [Alpaca API Documentation](https://alpaca.markets/docs/)
- [Interactive Brokers API](https://interactivebrokers.github.io/)
- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
