"""
Training Script for the RL Trading Bot
Uses PPO (Proximal Policy Optimization) algorithm from Stable-Baselines3.

Hyperparameter Guide:
    See finetuning_guide.md for detailed explanation of all parameters.
    
Quick Examples:
    # Basic training
    python train.py --symbol AAPL --timesteps 100000
    
    # Conservative (stable) training
    python train.py --symbol AAPL --timesteps 500000 --lr 0.0001 --n_steps 4096
    
    # Production training
    python train.py --symbol AAPL --timesteps 2000000 --lr 0.0001 --period 5y --net_arch large
"""

import os
import argparse
from datetime import datetime
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from src.data_loader import prepare_training_data, get_feature_columns
from src.envs.trading_env import TradingEnv


# Network architecture presets
NETWORK_ARCHITECTURES = {
    "small": dict(pi=[64, 64], vf=[64, 64]),
    "medium": dict(pi=[128, 128], vf=[128, 128]),
    "large": dict(pi=[256, 256, 128], vf=[256, 256, 128]),
    "xlarge": dict(pi=[512, 256, 128], vf=[512, 256, 128]),
}


def create_env(df, initial_balance=10000.0, transaction_fee=0.001):
    """Create a trading environment with the given data."""
    env = TradingEnv(
        df=df,
        initial_balance=initial_balance,
        transaction_fee_percent=transaction_fee,
        feature_columns=get_feature_columns()
    )
    return Monitor(env)


def train(
    symbol: str = "AAPL",
    total_timesteps: int = 100000,
    initial_balance: float = 10000.0,
    model_name: str = None,
    # PPO Core Parameters
    learning_rate: float = 0.0003,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    # PPO Advanced Parameters
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    # Data Parameters
    period: str = "2y",
    train_ratio: float = 0.8,
    transaction_fee: float = 0.001,
    # Network Architecture
    net_arch: str = None,
    # Training Options
    verbose: int = 1,
    eval_freq: int = 5000,
    checkpoint_freq: int = 10000
):
    """
    Train the RL trading agent.
    
    Args:
        symbol: Stock ticker symbol
        total_timesteps: Total number of training steps
        initial_balance: Starting balance for the agent
        model_name: Name for saving the model
        
        PPO Core Parameters:
        learning_rate: Learning rate for PPO (default: 3e-4)
        n_steps: Number of steps per update (default: 2048)
        batch_size: Minibatch size (default: 64)
        n_epochs: Number of epochs per update (default: 10)
        
        PPO Advanced Parameters:
        gamma: Discount factor (default: 0.99)
        gae_lambda: GAE lambda for advantage estimation (default: 0.95)
        clip_range: PPO clip range (default: 0.2)
        ent_coef: Entropy coefficient for exploration (default: 0.01)
        vf_coef: Value function coefficient (default: 0.5)
        max_grad_norm: Max gradient norm for clipping (default: 0.5)
        
        Data Parameters:
        period: Data period for training (default: "2y")
        train_ratio: Train/test split ratio (default: 0.8)
        transaction_fee: Transaction fee percentage (default: 0.001)
        
        Network Architecture:
        net_arch: Network architecture preset (small/medium/large/xlarge)
        
        Training Options:
        verbose: Verbosity level
        eval_freq: Evaluation frequency in steps
        checkpoint_freq: Checkpoint save frequency in steps
    
    Returns:
        Trained model and model path
    """
    print("=" * 60)
    print("RL Trading Bot - Training")
    print("=" * 60)
    
    # Prepare data
    print(f"\n1. Loading data for {symbol}...")
    print(f"   Data period: {period}")
    print(f"   Train/Test ratio: {train_ratio}")
    train_df, test_df = prepare_training_data(symbol=symbol, period=period, train_ratio=train_ratio)
    
    # Create environments
    print("\n2. Creating training environment...")
    print(f"   Initial balance: ${initial_balance:,.2f}")
    print(f"   Transaction fee: {transaction_fee*100:.2f}%")
    train_env = create_env(train_df, initial_balance, transaction_fee)
    eval_env = create_env(test_df, initial_balance, transaction_fee)
    
    # Create model directory
    models_dir = "models"
    logs_dir = "logs"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    
    # Model name
    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"ppo_trading_{symbol}_{timestamp}"
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,
        save_path=models_dir,
        name_prefix=model_name
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=models_dir,
        log_path=logs_dir,
        eval_freq=eval_freq,
        deterministic=True,
        render=False,
        n_eval_episodes=5
    )
    
    # Policy kwargs (network architecture)
    policy_kwargs = None
    if net_arch and net_arch in NETWORK_ARCHITECTURES:
        policy_kwargs = dict(
            net_arch=NETWORK_ARCHITECTURES[net_arch],
            activation_fn=torch.nn.Tanh
        )
        print(f"\n   Network architecture: {net_arch}")
        print(f"   Policy network: {NETWORK_ARCHITECTURES[net_arch]['pi']}")
        print(f"   Value network: {NETWORK_ARCHITECTURES[net_arch]['vf']}")
    
    # Create PPO model
    print("\n3. Initializing PPO model...")
    print(f"   Learning Rate: {learning_rate}")
    print(f"   Steps per Update: {n_steps}")
    print(f"   Batch Size: {batch_size}")
    print(f"   Epochs per Update: {n_epochs}")
    print(f"   Gamma (discount): {gamma}")
    print(f"   GAE Lambda: {gae_lambda}")
    print(f"   Clip Range: {clip_range}")
    print(f"   Entropy Coef: {ent_coef}")
    print(f"   Value Function Coef: {vf_coef}")
    print(f"   Max Grad Norm: {max_grad_norm}")
    
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        policy_kwargs=policy_kwargs,
        verbose=verbose,
        tensorboard_log=logs_dir
    )
    
    # Train the model
    print(f"\n4. Training for {total_timesteps:,} timesteps...")
    print("   This may take a while. The agent is learning from its mistakes!")
    print("-" * 60)
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True
    )
    
    # Save final model
    model_path = os.path.join(models_dir, f"{model_name}_final")
    model.save(model_path)
    print(f"\n5. Model saved to: {model_path}.zip")
    
    # Test the trained model
    print("\n6. Quick evaluation on test data...")
    test_env = TradingEnv(
        df=test_df,
        initial_balance=initial_balance,
        feature_columns=get_feature_columns()
    )
    
    obs, _ = test_env.reset()
    total_reward = 0
    
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            break
    
    stats = test_env.get_portfolio_stats()
    print("-" * 60)
    print("Test Results:")
    print(f"   Initial Balance: ${stats['initial_value']:,.2f}")
    print(f"   Final Balance:   ${stats['final_value']:,.2f}")
    print(f"   Total Return:    {stats['total_return_pct']:+.2f}%")
    print(f"   Total Trades:    {stats['total_trades']}")
    print(f"   Max Drawdown:    {stats['max_drawdown_pct']:.2f}%")
    print("=" * 60)
    
    return model, model_path


def main():
    parser = argparse.ArgumentParser(
        description="Train the RL Trading Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic training
    python train.py --symbol AAPL --timesteps 100000
    
    # Conservative (stable) training  
    python train.py --symbol AAPL --timesteps 500000 --lr 0.0001 --n_steps 4096
    
    # Aggressive (exploratory) training
    python train.py --symbol AAPL --timesteps 1000000 --ent_coef 0.05
    
    # Long-term focus
    python train.py --symbol AAPL --timesteps 2000000 --gamma 0.995 --lr 0.00005
    
    # Production training
    python train.py --symbol AAPL --timesteps 2000000 --lr 0.0001 --period 5y --net_arch large

See finetuning_guide.md for detailed parameter explanations.
        """
    )
    
    # Basic Parameters
    parser.add_argument("--symbol", "-s", type=str, default="AAPL", 
                        help="Stock ticker symbol (default: AAPL)")
    parser.add_argument("--timesteps", "-t", type=int, default=100000, 
                        help="Total training timesteps (default: 100000)")
    parser.add_argument("--balance", type=float, default=10000.0, 
                        help="Initial balance (default: 10000)")
    parser.add_argument("--name", type=str, default=None, 
                        help="Model name for saving")
    
    # PPO Core Parameters
    parser.add_argument("--lr", type=float, default=0.0003, 
                        help="Learning rate (default: 0.0003)")
    parser.add_argument("--n_steps", type=int, default=2048, 
                        help="Steps per update (default: 2048)")
    parser.add_argument("--batch_size", type=int, default=64, 
                        help="Batch size (default: 64)")
    parser.add_argument("--n_epochs", type=int, default=10, 
                        help="Epochs per update (default: 10)")
    
    # PPO Advanced Parameters
    parser.add_argument("--gamma", type=float, default=0.99, 
                        help="Discount factor (default: 0.99)")
    parser.add_argument("--gae_lambda", type=float, default=0.95, 
                        help="GAE lambda (default: 0.95)")
    parser.add_argument("--clip_range", type=float, default=0.2, 
                        help="PPO clip range (default: 0.2)")
    parser.add_argument("--ent_coef", type=float, default=0.01, 
                        help="Entropy coefficient for exploration (default: 0.01)")
    parser.add_argument("--vf_coef", type=float, default=0.5, 
                        help="Value function coefficient (default: 0.5)")
    parser.add_argument("--max_grad_norm", type=float, default=0.5, 
                        help="Max gradient norm (default: 0.5)")
    
    # Data Parameters
    parser.add_argument("--period", type=str, default="2y", 
                        help="Data period: 1y, 2y, 5y, 10y, max (default: 2y)")
    parser.add_argument("--train_ratio", type=float, default=0.8, 
                        help="Train/test split ratio (default: 0.8)")
    parser.add_argument("--transaction_fee", type=float, default=0.001, 
                        help="Transaction fee percentage (default: 0.001)")
    
    # Network Architecture
    parser.add_argument("--net_arch", type=str, default=None,
                        choices=["small", "medium", "large", "xlarge"],
                        help="Network architecture preset")
    
    # Training Options
    parser.add_argument("--eval_freq", type=int, default=5000, 
                        help="Evaluation frequency (default: 5000)")
    parser.add_argument("--checkpoint_freq", type=int, default=10000, 
                        help="Checkpoint frequency (default: 10000)")
    parser.add_argument("--verbose", type=int, default=1, 
                        help="Verbosity level (default: 1)")
    
    args = parser.parse_args()
    
    train(
        symbol=args.symbol,
        total_timesteps=args.timesteps,
        initial_balance=args.balance,
        model_name=args.name,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        period=args.period,
        train_ratio=args.train_ratio,
        transaction_fee=args.transaction_fee,
        net_arch=args.net_arch,
        verbose=args.verbose,
        eval_freq=args.eval_freq,
        checkpoint_freq=args.checkpoint_freq
    )


if __name__ == "__main__":
    main()
