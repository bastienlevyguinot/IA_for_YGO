"""
Proximal Policy Optimization (PPO) training for Yu-Gi-Oh! environment.

This script uses Stable-Baselines3 with action masking (sb3-contrib).
PPO is generally better than DQN for:
- Large action spaces
- Partially observable environments (POMDP)
- Long-horizon tasks

Installation:
    pip install stable-baselines3 sb3-contrib tensorboard
"""

import os
import numpy as np
from typing import Callable

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3.common.callbacks import (
    BaseCallback,
    EvalCallback,
    CheckpointCallback
)
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

# Masked PPO for action masking
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib.common.maskable.evaluation import evaluate_policy

from yugioh_env import YugiohEnv
from yugioh_bot import heuristic_bot_policy

# Configuration
TIMESTEPS = int(os.environ.get("TIMESTEPS", "1_000_000"))  # 1M steps
EVAL_FREQ = 10_000       # Evaluate every 10k steps
CHECKPOINT_FREQ = 50_000  # Save checkpoint every 50k steps
LOG_DIR = "./logs_ppo/"
TENSORBOARD_DIR = "./tensorboard_ppo/"


class TensorboardCallback(BaseCallback):
    """Custom callback for logging additional metrics to TensorBoard."""
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_wins = []
    
    def _on_step(self) -> bool:
        # Check if episode is done
        for idx, done in enumerate(self.locals.get("dones", [])):
            if done:
                # Get episode info
                info = self.locals["infos"][idx]
                reward = self.locals["rewards"][idx]
                
                # Log metrics
                self.logger.record("episode/reward", reward)
                
                if "winner" in info:
                    win = 1 if info["winner"] == 0 else 0  # Agent is player 0
                    self.logger.record("episode/win_rate", win)
                
                if "steps" in info:
                    self.logger.record("episode/length", info["steps"])
        
        return True


def mask_fn(env: gym.Env) -> np.ndarray:
    """
    Action mask function for ActionMasker wrapper.
    
    Args:
        env: The environment
    
    Returns:
        Boolean mask of valid actions (1 = valid, 0 = invalid)
    """
    # Get legal actions from environment
    legal_actions = env.get_wrapper_attr("legal_actions")
    
    # Create mask
    mask = np.zeros(env.action_space.n, dtype=np.int8)
    if legal_actions:
        mask[legal_actions] = 1
    else:
        # Fallback: allow all actions if no mask provided
        mask[:] = 1
    
    return mask


def make_env(rank: int = 0, seed: int = 0) -> Callable:
    """
    Create a wrapped Yu-Gi-Oh environment.
    
    Args:
        rank: Index of the environment (for parallel envs)
        seed: Random seed
    
    Returns:
        Function that creates the environment
    """
    def _init():
        env = YugiohEnv(
            opponent_policy=heuristic_bot_policy,
            max_turns=100
        )
        env.reset(seed=seed + rank)
        
        # Add legal_actions attribute for ActionMasker
        def get_legal_actions():
            return env.info.get("legal_actions", list(range(env.action_space.n)))
        env.legal_actions = property(lambda self: get_legal_actions())
        
        # Wrap with Monitor for logging
        env = Monitor(env, LOG_DIR)
        
        # Wrap with ActionMasker for action masking
        env = ActionMasker(env, mask_fn)
        
        return env
    
    return _init


def train():
    """Main training function."""
    print("=" * 60)
    print("Yu-Gi-Oh PPO Training with Stable-Baselines3")
    print("=" * 60)
    
    # Create directories
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(TENSORBOARD_DIR, exist_ok=True)
    
    # Create vectorized environment
    print("\nCreating environment...")
    env = DummyVecEnv([make_env(rank=0, seed=42)])
    
    # Create evaluation environment
    eval_env = DummyVecEnv([make_env(rank=1, seed=100)])
    
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Initialize PPO agent
    print("\nInitializing MaskablePPO agent...")
    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,          # Steps per update
        batch_size=64,         # Minibatch size
        n_epochs=10,           # Training epochs per update
        gamma=0.99,            # Discount factor
        gae_lambda=0.95,       # GAE parameter
        clip_range=0.2,        # PPO clip range
        ent_coef=0.01,         # Entropy coefficient (exploration)
        vf_coef=0.5,           # Value function coefficient
        max_grad_norm=0.5,     # Gradient clipping
        verbose=1,
        tensorboard_log=TENSORBOARD_DIR,
        device="auto"  # Automatically use GPU if available
    )
    
    print(f"\nUsing device: {model.device}")
    print(f"Policy architecture: {model.policy}")
    
    # Callbacks
    tensorboard_callback = TensorboardCallback()
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=LOG_DIR,
        log_path=LOG_DIR,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=1
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ,
        save_path=LOG_DIR,
        name_prefix="yugioh_ppo"
    )
    
    # Train
    print(f"\n{'='*60}")
    print(f"Training for {TIMESTEPS:,} timesteps...")
    print(f"Evaluation frequency: every {EVAL_FREQ:,} steps")
    print(f"Checkpoint frequency: every {CHECKPOINT_FREQ:,} steps")
    print(f"{'='*60}\n")
    
    model.learn(
        total_timesteps=TIMESTEPS,
        callback=[tensorboard_callback, eval_callback, checkpoint_callback],
        progress_bar=True
    )
    
    # Save final model
    model.save("yugioh_ppo_final")
    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Final model saved: yugioh_ppo_final.zip")
    print(f"Best model saved: {LOG_DIR}/best_model.zip")
    print(f"\nView training progress with:")
    print(f"  tensorboard --logdir {TENSORBOARD_DIR}")
    print("=" * 60)
    
    env.close()
    eval_env.close()


def evaluate():
    """Evaluate a trained model."""
    print("=" * 60)
    print("Evaluating trained PPO model")
    print("=" * 60)
    
    # Load model
    model_path = "yugioh_ppo_final.zip"
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Train a model first with: python IA_Training_YGO_PPO.py")
        return
    
    print(f"\nLoading model from {model_path}...")
    model = MaskablePPO.load(model_path)
    
    # Create evaluation environment
    env = DummyVecEnv([make_env(rank=0, seed=999)])
    
    # Evaluate
    print("\nEvaluating for 100 episodes...")
    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        n_eval_episodes=100,
        deterministic=True
    )
    
    print(f"\n{'='*60}")
    print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    print("=" * 60)
    
    env.close()


def play_demo():
    """Play a demo game with visualization."""
    print("=" * 60)
    print("Playing demo game with trained PPO model")
    print("=" * 60)
    
    # Load model
    model_path = "yugioh_ppo_final.zip"
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
    
    print(f"\nLoading model from {model_path}...")
    model = MaskablePPO.load(model_path)
    
    # Create environment
    env = make_env(rank=0, seed=42)()
    
    # Play one episode
    obs = env.reset()
    done = False
    total_reward = 0
    steps = 0
    
    print("\nPlaying episode...")
    while not done and steps < 1000:
        # Get action mask
        action_masks = env.action_masks()
        
        # Predict action
        action, _states = model.predict(obs, action_masks=action_masks, deterministic=True)
        
        # Take step
        obs, reward, done, info = env.step(action)
        total_reward += reward
        steps += 1
        
        if steps % 50 == 0:
            print(f"Step {steps}: reward = {reward:.3f}")
    
    print(f"\n{'='*60}")
    print(f"Episode finished!")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Steps: {steps}")
    if "winner" in info:
        winner_name = "Agent" if info["winner"] == 0 else "Bot"
        print(f"Winner: {winner_name}")
    print("=" * 60)
    
    env.close()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        if command == "eval":
            evaluate()
        elif command == "play":
            play_demo()
        else:
            print(f"Unknown command: {command}")
            print("Usage: python IA_Training_YGO_PPO.py [train|eval|play]")
    else:
        # Default: train
        train()
