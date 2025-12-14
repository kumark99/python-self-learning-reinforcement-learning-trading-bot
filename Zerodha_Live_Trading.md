# Zerodha Kite Integration for Live Trading

This guide provides comprehensive instructions for integrating your RL trading bot with Zerodha Kite for live trading on NSE/BSE.

## Prerequisites

1. **Zerodha Trading Account** - Active demat and trading account
2. **Kite Connect API Subscription** - ₹2,000/month from [Kite Connect](https://kite.trade/)
3. **API Credentials** - API Key and API Secret from Kite Connect dashboard

## Step-by-Step Integration

### Step 1: Get Kite Connect API Access

1. Go to [https://developers.kite.trade/](https://developers.kite.trade/)
2. Create a Kite Connect app
3. Pay the monthly subscription (₹2,000/month)
4. Note down your **API Key** and **API Secret**
5. Set up a **Redirect URL** (can be `http://127.0.0.1:5000/callback` for local testing)

### Step 2: Install Required Package

```bash
pip install kiteconnect flask
```

### Step 3: Authentication Flow

Zerodha uses **OAuth 2.0** - you need to generate an access token daily:

```python
from kiteconnect import KiteConnect

# Initialize with API key
kite = KiteConnect(api_key="your_api_key")

# Step 1: Generate login URL (do this once daily)
login_url = kite.login_url()
print(f"Login here: {login_url}")

# Step 2: After login, you'll be redirected with a request_token
# Extract it from: http://127.0.0.1:5000/callback?request_token=XXXX&status=success

# Step 3: Generate access token
request_token = "token_from_redirect_url"
data = kite.generate_session(request_token, api_secret="your_api_secret")
access_token = data["access_token"]

# Step 4: Set access token for the session
kite.set_access_token(access_token)
```

## Project Structure

```
zerodha/
├── __init__.py
├── config.py              # Configuration and credentials
├── token_generator.py     # Daily token generation (Flask app)
├── live_trader.py         # Main live trading module
├── trade.py               # Entry point for live trading
└── utils.py               # Utility functions
```

## Key Differences: Zerodha vs Alpaca

| Feature | Zerodha (Kite) | Alpaca |
|---------|---------------|--------|
| **Market** | NSE/BSE (India) | NYSE/NASDAQ (US) |
| **API Cost** | ₹2,000/month | Free |
| **Token Validity** | 1 day (needs daily refresh) | Long-lived |
| **Paper Trading** | Not available | Available |
| **Authentication** | OAuth 2.0 (browser login) | API Key only |
| **Order Types** | MIS, CNC, NRML | Day, GTC |

## Important Zerodha-Specific Considerations

### 1. Daily Token Refresh
- Access tokens expire at 6 AM IST daily
- You need to automate the login process or manually generate tokens

### 2. Product Types
- `MIS` (Margin Intraday Square-off) - Intraday only, auto-squared off at 3:20 PM
- `CNC` (Cash and Carry) - Delivery, no leverage
- `NRML` (Normal) - F&O positions

### 3. Market Timings (IST)
- Pre-open: 9:00 AM - 9:15 AM
- Regular: 9:15 AM - 3:30 PM
- Post-close: 3:40 PM - 4:00 PM

### 4. Symbol Format
- Use NSE symbols directly: `RELIANCE`, `TCS`, `INFY`
- For F&O: `RELIANCE24DEC2500CE` (format varies)

### 5. Rate Limits
- 3 requests per second
- 200 orders per minute

## Usage

### 1. Generate Daily Token

```bash
# Start the token generator server
python zerodha/token_generator.py

# Open browser to http://127.0.0.1:5000/
# Login with Zerodha credentials
# Token will be saved automatically
```

### 2. Start Live Trading

```bash
# Set environment variables
export KITE_API_KEY="your_api_key"
export KITE_API_SECRET="your_api_secret"

# Run the trader
python zerodha/trade.py --symbol RELIANCE --model models/ppo_trader_RELIANCE.zip
```

## Testing Strategy (Since No Paper Trading)

1. **Backtest extensively** with historical NSE data
2. **Start with minimum quantity** (1 share)
3. **Use limit orders** instead of market orders initially
4. **Set strict stop-losses** in code
5. **Monitor manually** for the first few days

## Environment Variables

```bash
export KITE_API_KEY="your_api_key"
export KITE_API_SECRET="your_api_secret"
```

## Checklist Before Going Live

- [ ] Kite Connect subscription active (₹2,000/month)
- [ ] API Key and Secret obtained
- [ ] Model trained on NSE stock data (not US stocks)
- [ ] Token generation script working
- [ ] Stop-loss logic tested
- [ ] Risk parameters configured (max 1-2% per trade)
- [ ] Market hours logic verified (9:15 AM - 3:30 PM IST)
- [ ] Sufficient margin in trading account
- [ ] Emergency stop mechanism ready (Ctrl+C or kill switch)

## Risk Warning

⚠️ **IMPORTANT**: Live trading involves real money and significant risk. Always:
- Start with minimal capital
- Test thoroughly in backtest mode
- Never trade more than you can afford to lose
- Monitor the bot continuously during initial deployment
