"""
Zerodha Kite Connect Configuration

This module handles configuration and credentials management for Zerodha trading.
"""

import os
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ZerodhaConfig:
    """Configuration for Zerodha Kite Connect API."""
    
    api_key: str
    api_secret: str
    redirect_url: str = "http://127.0.0.1:5000/callback"
    
    # Trading parameters
    max_position_size: float = 0.1  # 10% of capital per trade
    max_loss_percent: float = 0.02  # 2% max loss per trade (stop-loss)
    default_product: str = "MIS"  # MIS for intraday, CNC for delivery
    
    # Market timing (IST)
    market_open_hour: int = 9
    market_open_minute: int = 15
    market_close_hour: int = 15
    market_close_minute: int = 30
    
    # Rate limiting
    requests_per_second: int = 3
    orders_per_minute: int = 200
    
    @classmethod
    def from_env(cls) -> "ZerodhaConfig":
        """Load configuration from environment variables."""
        api_key = os.getenv("KITE_API_KEY")
        api_secret = os.getenv("KITE_API_SECRET")
        
        if not api_key or not api_secret:
            raise ValueError(
                "KITE_API_KEY and KITE_API_SECRET environment variables must be set.\n"
                "Set them using:\n"
                "  export KITE_API_KEY='your_api_key'\n"
                "  export KITE_API_SECRET='your_api_secret'"
            )
        
        return cls(api_key=api_key, api_secret=api_secret)
    
    @classmethod
    def from_file(cls, config_path: str = "zerodha_config.json") -> "ZerodhaConfig":
        """Load configuration from a JSON file."""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(path, "r") as f:
            config_data = json.load(f)
        
        return cls(**config_data)
    
    def save_to_file(self, config_path: str = "zerodha_config.json"):
        """Save configuration to a JSON file (excluding secrets)."""
        config_data = {
            "redirect_url": self.redirect_url,
            "max_position_size": self.max_position_size,
            "max_loss_percent": self.max_loss_percent,
            "default_product": self.default_product,
            "market_open_hour": self.market_open_hour,
            "market_open_minute": self.market_open_minute,
            "market_close_hour": self.market_close_hour,
            "market_close_minute": self.market_close_minute,
        }
        
        with open(config_path, "w") as f:
            json.dump(config_data, f, indent=2)


# Token storage path
TOKEN_FILE = Path(__file__).parent.parent / "access_token.json"


def save_access_token(access_token: str):
    """Save the access token to a file."""
    with open(TOKEN_FILE, "w") as f:
        json.dump({"access_token": access_token}, f)
    print(f"Access token saved to {TOKEN_FILE}")


def load_access_token() -> str:
    """Load the access token from file."""
    if not TOKEN_FILE.exists():
        raise FileNotFoundError(
            f"Access token file not found: {TOKEN_FILE}\n"
            "Run 'python zerodha/token_generator.py' to generate a new token."
        )
    
    with open(TOKEN_FILE, "r") as f:
        data = json.load(f)
    
    return data["access_token"]


def is_token_valid() -> bool:
    """Check if a token file exists (Note: doesn't verify if token is still valid)."""
    return TOKEN_FILE.exists()
