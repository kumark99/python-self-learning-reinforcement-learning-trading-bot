#!/usr/bin/env python3
"""
Zerodha Live Trading Entry Point

This script starts the live trading bot using the trained RL model.

Usage:
    python zerodha/trade.py --symbol RELIANCE --model models/ppo_trader_RELIANCE.zip
    
Before running:
    1. Set environment variables:
       export KITE_API_KEY='your_api_key'
       export KITE_API_SECRET='your_api_secret'
       
    2. Generate daily access token:
       python zerodha/token_generator.py
"""

import argparse
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zerodha.config import ZerodhaConfig, load_access_token, is_token_valid
from zerodha.live_trader import ZerodhaLiveTrader
from zerodha.utils import get_popular_stocks


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Zerodha Live Trading Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Trade RELIANCE with default settings
    python zerodha/trade.py --symbol RELIANCE
    
    # Trade with custom model and interval
    python zerodha/trade.py --symbol TCS --model models/ppo_trader_TCS.zip --interval 300
    
    # Trade with delivery (CNC) instead of intraday (MIS)
    python zerodha/trade.py --symbol INFY --product CNC
    
Popular NSE Stocks:
    RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK, SBIN, BHARTIARTL, KOTAKBANK, ITC, LT
        """
    )
    
    parser.add_argument(
        "--symbol", "-s",
        type=str,
        required=True,
        help="NSE trading symbol (e.g., RELIANCE, TCS, INFY)"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Path to trained model file (default: models/ppo_trader_{symbol}.zip)"
    )
    
    parser.add_argument(
        "--interval", "-i",
        type=int,
        default=60,
        help="Seconds between trading checks (default: 60)"
    )
    
    parser.add_argument(
        "--product", "-p",
        type=str,
        choices=["MIS", "CNC"],
        default="MIS",
        help="Product type: MIS (intraday) or CNC (delivery). Default: MIS"
    )
    
    parser.add_argument(
        "--max-position", 
        type=float,
        default=0.1,
        help="Max position size as fraction of capital (default: 0.1 = 10%%)"
    )
    
    parser.add_argument(
        "--stop-loss",
        type=float,
        default=0.02,
        help="Stop-loss as fraction (default: 0.02 = 2%%)"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without placing actual orders (simulation mode)"
    )
    
    parser.add_argument(
        "--list-stocks",
        action="store_true",
        help="List popular NSE stocks and exit"
    )
    
    return parser.parse_args()


def check_prerequisites():
    """Check if all prerequisites are met."""
    print("Checking prerequisites...")
    
    # Check environment variables
    api_key = os.getenv("KITE_API_KEY")
    api_secret = os.getenv("KITE_API_SECRET")
    
    if not api_key:
        print("❌ KITE_API_KEY environment variable not set")
        print("   Run: export KITE_API_KEY='your_api_key'")
        return False
    print("✅ KITE_API_KEY is set")
    
    if not api_secret:
        print("❌ KITE_API_SECRET environment variable not set")
        print("   Run: export KITE_API_SECRET='your_api_secret'")
        return False
    print("✅ KITE_API_SECRET is set")
    
    # Check access token
    if not is_token_valid():
        print("❌ Access token not found")
        print("   Run: python zerodha/token_generator.py")
        return False
    print("✅ Access token found")
    
    return True


def main():
    """Main entry point."""
    args = parse_args()
    
    # Handle --list-stocks
    if args.list_stocks:
        print("\nPopular NIFTY 50 Stocks:")
        print("-" * 40)
        stocks = get_popular_stocks()
        for i, stock in enumerate(stocks, 1):
            print(f"  {i:2}. {stock}")
        print("-" * 40)
        print(f"Total: {len(stocks)} stocks")
        return 0
    
    print("=" * 60)
    print("🚀 Zerodha Live Trading Bot")
    print("=" * 60)
    
    # Check prerequisites
    if not check_prerequisites():
        print("\n❌ Prerequisites not met. Please fix the issues above.")
        return 1
    
    # Determine model path
    model_path = args.model
    if model_path is None:
        model_path = f"models/ppo_trader_{args.symbol}.zip"
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"\n❌ Model not found: {model_path}")
        print(f"   Train a model first: python train.py --symbol {args.symbol}")
        return 1
    print(f"✅ Model found: {model_path}")
    
    # Load configuration
    try:
        config = ZerodhaConfig.from_env()
        config.default_product = args.product
        config.max_position_size = args.max_position
        config.max_loss_percent = args.stop_loss
    except ValueError as e:
        print(f"\n❌ Configuration error: {e}")
        return 1
    
    # Load access token
    try:
        access_token = load_access_token()
    except FileNotFoundError as e:
        print(f"\n❌ {e}")
        return 1
    
    # Print configuration
    print("\nConfiguration:")
    print(f"  Symbol: {args.symbol}")
    print(f"  Model: {model_path}")
    print(f"  Product: {args.product} ({'Intraday' if args.product == 'MIS' else 'Delivery'})")
    print(f"  Max Position: {args.max_position * 100}% of capital")
    print(f"  Stop-Loss: {args.stop_loss * 100}%")
    print(f"  Check Interval: {args.interval}s")
    
    if args.dry_run:
        print("\n⚠️  DRY RUN MODE - No actual orders will be placed")
    
    print("\n" + "=" * 60)
    
    # Confirm before starting
    if not args.dry_run:
        print("\n⚠️  WARNING: This will execute REAL trades with REAL money!")
        response = input("Type 'YES' to confirm and start trading: ")
        if response != "YES":
            print("Aborted by user.")
            return 0
    
    # Initialize and run trader
    try:
        trader = ZerodhaLiveTrader(
            api_key=config.api_key,
            access_token=access_token,
            model_path=model_path,
            config=config
        )
        
        # Start trading
        trader.run(
            symbol=args.symbol,
            interval_seconds=args.interval
        )
        
    except KeyboardInterrupt:
        print("\n\nTrading stopped by user.")
        return 0
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
