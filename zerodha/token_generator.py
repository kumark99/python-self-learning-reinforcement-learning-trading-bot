"""
Zerodha Kite Token Generator

This Flask application helps generate daily access tokens for Kite Connect API.
Run this script and open http://127.0.0.1:5000/ in your browser to authenticate.

Usage:
    python zerodha/token_generator.py
    
Then open http://127.0.0.1:5000/ in your browser and login with Zerodha credentials.
"""

from flask import Flask, request, redirect, render_template_string
from kiteconnect import KiteConnect
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zerodha.config import ZerodhaConfig, save_access_token

app = Flask(__name__)

# Load configuration
try:
    config = ZerodhaConfig.from_env()
except ValueError as e:
    print(f"Error: {e}")
    print("\nPlease set the environment variables before running:")
    print("  export KITE_API_KEY='your_api_key'")
    print("  export KITE_API_SECRET='your_api_secret'")
    sys.exit(1)

kite = KiteConnect(api_key=config.api_key)

# HTML Templates
HOME_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Zerodha Token Generator</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 600px;
            margin: 50px auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 { color: #387ed1; }
        .btn {
            display: inline-block;
            padding: 15px 30px;
            background-color: #387ed1;
            color: white;
            text-decoration: none;
            border-radius: 5px;
            font-size: 16px;
            margin-top: 20px;
        }
        .btn:hover { background-color: #2d6ab8; }
        .warning {
            background-color: #fff3cd;
            border: 1px solid #ffc107;
            padding: 15px;
            border-radius: 5px;
            margin-top: 20px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔐 Zerodha Token Generator</h1>
        <p>Click the button below to login with your Zerodha credentials and generate a new access token.</p>
        <p><strong>Note:</strong> Tokens expire daily at 6 AM IST. You need to regenerate them each trading day.</p>
        
        <a href="{{ login_url }}" class="btn">Login with Zerodha</a>
        
        <div class="warning">
            <strong>⚠️ Security Note:</strong> Never share your access token with anyone. 
            This token provides full access to your trading account.
        </div>
    </div>
</body>
</html>
"""

SUCCESS_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Token Generated Successfully</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 600px;
            margin: 50px auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 { color: #28a745; }
        .success {
            background-color: #d4edda;
            border: 1px solid #28a745;
            padding: 15px;
            border-radius: 5px;
            margin-top: 20px;
        }
        .token {
            background-color: #f8f9fa;
            padding: 10px;
            border-radius: 5px;
            font-family: monospace;
            word-break: break-all;
            margin-top: 10px;
        }
        .instructions {
            margin-top: 20px;
            padding: 15px;
            background-color: #e7f1ff;
            border-radius: 5px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>✅ Token Generated Successfully!</h1>
        
        <div class="success">
            <p><strong>Access token has been saved!</strong></p>
            <p>Token preview: <code>{{ token_preview }}...</code></p>
        </div>
        
        <div class="instructions">
            <h3>Next Steps:</h3>
            <ol>
                <li>Close this browser window</li>
                <li>Stop the token generator server (Ctrl+C in terminal)</li>
                <li>Run your trading bot:
                    <div class="token">python zerodha/trade.py --symbol RELIANCE</div>
                </li>
            </ol>
        </div>
        
        <p><strong>Token valid until:</strong> Tomorrow 6:00 AM IST</p>
    </div>
</body>
</html>
"""

ERROR_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Token Generation Failed</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 600px;
            margin: 50px auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 { color: #dc3545; }
        .error {
            background-color: #f8d7da;
            border: 1px solid #dc3545;
            padding: 15px;
            border-radius: 5px;
            margin-top: 20px;
        }
        .btn {
            display: inline-block;
            padding: 10px 20px;
            background-color: #387ed1;
            color: white;
            text-decoration: none;
            border-radius: 5px;
            margin-top: 20px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>❌ Token Generation Failed</h1>
        
        <div class="error">
            <p><strong>Error:</strong> {{ error }}</p>
        </div>
        
        <a href="/" class="btn">Try Again</a>
    </div>
</body>
</html>
"""


@app.route("/")
def home():
    """Home page with login button."""
    login_url = kite.login_url()
    return render_template_string(HOME_TEMPLATE, login_url=login_url)


@app.route("/callback")
def callback():
    """OAuth callback to receive the request token and generate access token."""
    request_token = request.args.get("request_token")
    status = request.args.get("status")
    
    if status != "success" or not request_token:
        error = request.args.get("message", "Authentication failed or cancelled")
        return render_template_string(ERROR_TEMPLATE, error=error)
    
    try:
        # Generate session (access token)
        data = kite.generate_session(request_token, api_secret=config.api_secret)
        access_token = data["access_token"]
        
        # Save the token
        save_access_token(access_token)
        
        # Show success page
        token_preview = access_token[:20]
        return render_template_string(SUCCESS_TEMPLATE, token_preview=token_preview)
        
    except Exception as e:
        return render_template_string(ERROR_TEMPLATE, error=str(e))


def main():
    """Main entry point."""
    print("=" * 60)
    print("Zerodha Kite Token Generator")
    print("=" * 60)
    print()
    print("1. Open your browser and go to: http://127.0.0.1:5000/")
    print("2. Click 'Login with Zerodha' and enter your credentials")
    print("3. After successful login, the token will be saved automatically")
    print()
    print("Press Ctrl+C to stop the server after token is generated")
    print("=" * 60)
    print()
    
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
