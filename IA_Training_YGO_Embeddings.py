"""
Deep Q-Network (DQN) with Card Embeddings for Yu-Gi-Oh!

This script trains a DQN agent using card embeddings to play Yu-Gi-Oh!
against a random opponent. Target: 95%+ winrate.
"""

import os
import time
import random
import numpy as np
from collections import deque
from typing import List, Tuple
import torch

from yugioh_env import YugiohEnv, decode_action
from yugioh_bot import heuristic_bot_policy
from encode_with_embeddings import encode_state_with_ids, NUMERIC_STATE_DIM, MAX_CARD_IDS
from dqn_with_embeddings import DQNAgent_Embeddings

# ============================
# HYPERPARAMETERS
# ============================
NUM_CARDS = 200                  # Maximum number of unique cards
CARD_EMBEDDING_DIM = 32          # Size of card embedding vectors
GAMMA = 0.99                     # Discount factor
LEARNING_RATE = 5e-4             # Learning rate (higher for faster convergence)
BATCH_SIZE = 64                  # Batch size for training
MEMORY_SIZE = 50000              # Replay buffer size
EPSILON_START = 1.0              # Starting exploration rate
EPSILON_END = 0.05               # Minimum exploration rate
EPSILON_DECAY = 0.995            # Epsilon decay per episode
TARGET_UPDATE_EPISODES = 10      # Update target network every N episodes
GRAD_CLIP_NORM = 10.0            # Gradient clipping
MAX_STEPS = 500                  # Max steps per episode
EVAL_FREQ = 50                   # Evaluate every N episodes
EVAL_GAMES = 20                  # Number of evaluation games
TARGET_WINRATE = 0.95            # Target winrate to consider training successful
MAX_EPISODES = 2000              # Maximum training episodes

# Paths
MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_dqn_embeddings.pth")
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "final_dqn_embeddings.pth")

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================
# REPLAY MEMORY
# ============================
class ReplayMemory:
    """Experience replay buffer for DQN."""
    
    def __init__(self, capacity: int):
        self.memory = deque(maxlen=capacity)
    
    def push(self, experience: Tuple):
        """Add experience to memory."""
        self.memory.append(experience)
    
    def sample(self, batch_size: int) -> List[Tuple]:
        """Sample random batch from memory."""
        return random.sample(self.memory, batch_size)
    
    def __len__(self) -> int:
        return len(self.memory)


# ============================
# EVALUATION
# ============================
def evaluate_agent(
    agent: DQNAgent_Embeddings,
    num_games: int = 20,
    verbose: bool = False,
) -> dict:
    """
    Evaluate agent against random bot.
    
    Returns:
        Dict with winrate, avg_steps, avg_lp_diff, etc.
    """
    env = YugiohEnv(opponent_policy=heuristic_bot_policy, use_real_cards=True, max_turns=100)
    
    wins = 0
    total_steps = 0
    total_lp_diff = 0
    results = []
    
    for game in range(num_games):
        obs, info = env.reset()
        numeric_state, card_ids = encode_state_with_ids(env.board, 0)
        done = False
        steps = 0
        
        while not done and steps < MAX_STEPS:
            if env.done:
                break
            
            legal_actions = env._get_legal_actions()
            if not legal_actions:
                break
            
            # Greedy action (no exploration during eval)
            action = agent.select_action(numeric_state, card_ids, legal_actions, epsilon=0.0)
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
            
            if not done:
                numeric_state, card_ids = encode_state_with_ids(env.board, 0)
        
        # Check result
        agent_lp = env.board.players[0].life_points
        opp_lp = env.board.players[1].life_points
        won = agent_lp > opp_lp
        
        if won:
            wins += 1
        
        total_steps += steps
        total_lp_diff += (agent_lp - opp_lp)
        results.append({"won": won, "steps": steps, "agent_lp": agent_lp, "opp_lp": opp_lp})
        
        if verbose:
            status = "WIN" if won else "LOSS"
            print(f"  Game {game+1}/{num_games}: {status} | Steps: {steps} | LP: {agent_lp} vs {opp_lp}")
    
    env.close()
    
    winrate = wins / num_games
    avg_steps = total_steps / num_games
    avg_lp_diff = total_lp_diff / num_games
    
    return {
        "winrate": winrate,
        "wins": wins,
        "total_games": num_games,
        "avg_steps": avg_steps,
        "avg_lp_diff": avg_lp_diff,
        "results": results,
    }


# ============================
# TRAINING
# ============================
def train():
    """Main training loop."""
    
    print("=" * 60)
    print("DQN WITH CARD EMBEDDINGS - Yu-Gi-Oh! Training")
    print("=" * 60)
    print(f"Target: {TARGET_WINRATE*100:.0f}% winrate vs random bot")
    print(f"Max episodes: {MAX_EPISODES}")
    print(f"Evaluation: Every {EVAL_FREQ} episodes ({EVAL_GAMES} games)")
    print("=" * 60)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    
    # Environment
    env = YugiohEnv(opponent_policy=heuristic_bot_policy, use_real_cards=True, max_turns=100)
    action_size = env.action_space.n
    
    # Agent
    agent = DQNAgent_Embeddings(
        num_cards=NUM_CARDS,
        numeric_state_dim=NUMERIC_STATE_DIM,
        num_card_positions=MAX_CARD_IDS,
        action_size=action_size,
        device=device,
        card_embedding_dim=CARD_EMBEDDING_DIM,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
    )
    
    # Replay memory
    memory = ReplayMemory(MEMORY_SIZE)
    
    # Training state
    epsilon = EPSILON_START
    best_winrate = 0.0
    episode_rewards = []
    episode_lengths = []
    
    print(f"\n🧠 Model: {sum(p.numel() for p in agent.policy_net.parameters()):,} parameters")
    print(f"📦 Replay buffer: {MEMORY_SIZE:,} capacity")
    print(f"🎯 Card embeddings: {NUM_CARDS} cards × {CARD_EMBEDDING_DIM} dims\n")
    
    start_time = time.time()
    
    # ============================
    # MAIN TRAINING LOOP
    # ============================
    for episode in range(MAX_EPISODES):
        obs, info = env.reset()
        numeric_state, card_ids = encode_state_with_ids(env.board, 0)
        
        episode_reward = 0
        episode_loss = 0
        steps = 0
        
        for step in range(MAX_STEPS):
            # Check if env is done
            if env.done:
                break
            
            # Get legal actions
            legal_actions = env._get_legal_actions()
            if not legal_actions:
                break
            
            # Select action
            action = agent.select_action(numeric_state, card_ids, legal_actions, epsilon)
            
            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            steps += 1
            
            # Get next state
            if not done and not env.done:
                next_numeric_state, next_card_ids = encode_state_with_ids(env.board, 0)
                next_legal_actions = env._get_legal_actions()
            else:
                next_numeric_state = np.zeros(NUMERIC_STATE_DIM, dtype=np.float32)
                next_card_ids = np.zeros(MAX_CARD_IDS, dtype=np.int64)
                next_legal_actions = []
            
            # Store transition
            memory.push((
                numeric_state,
                card_ids,
                action,
                reward,
                next_numeric_state,
                next_card_ids,
                done,
                next_legal_actions,
            ))
            
            # Train if enough samples
            if len(memory) >= BATCH_SIZE:
                batch = memory.sample(BATCH_SIZE)
                loss = agent.train_step(batch)
                episode_loss += loss
            
            # Move to next state
            if not done:
                numeric_state = next_numeric_state
                card_ids = next_card_ids
            else:
                break
        
        # Episode finished
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        
        # Decay epsilon
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        
        # Update target network
        if (episode + 1) % TARGET_UPDATE_EPISODES == 0:
            agent.update_target_network()
        
        # Print progress
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            avg_length = np.mean(episode_lengths[-10:])
            avg_loss = episode_loss / max(steps, 1)
            
            print(f"Episode {episode+1}/{MAX_EPISODES} | "
                  f"Reward: {avg_reward:.2f} | "
                  f"Steps: {avg_length:.0f} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"ε: {epsilon:.3f}")
        
        # ============================
        # EVALUATION
        # ============================
        if (episode + 1) % EVAL_FREQ == 0:
            print(f"\n{'='*60}")
            print(f"EVALUATION after episode {episode+1}")
            print(f"{'='*60}")
            
            eval_results = evaluate_agent(agent, num_games=EVAL_GAMES, verbose=True)
            
            winrate = eval_results["winrate"]
            avg_steps = eval_results["avg_steps"]
            avg_lp_diff = eval_results["avg_lp_diff"]
            
            print(f"\n📊 Results:")
            print(f"   Winrate: {winrate*100:.1f}% ({eval_results['wins']}/{eval_results['total_games']})")
            print(f"   Avg steps: {avg_steps:.1f}")
            print(f"   Avg LP diff: {avg_lp_diff:+.0f}")
            
            # Save best model
            if winrate > best_winrate:
                best_winrate = winrate
                torch.save({
                    'episode': episode + 1,
                    'model_state_dict': agent.policy_net.state_dict(),
                    'optimizer_state_dict': agent.optimizer.state_dict(),
                    'winrate': winrate,
                    'epsilon': epsilon,
                }, BEST_MODEL_PATH)
                print(f"   ✅ New best model saved! (winrate: {winrate*100:.1f}%)")
            
            # Check if target reached
            if winrate >= TARGET_WINRATE:
                print(f"\n{'='*60}")
                print(f"🎉 TARGET REACHED! Winrate: {winrate*100:.1f}% >= {TARGET_WINRATE*100:.0f}%")
                print(f"{'='*60}")
                break
            
            print(f"{'='*60}\n")
    
    # ============================
    # TRAINING FINISHED
    # ============================
    env.close()
    
    elapsed_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Total episodes: {episode + 1}")
    print(f"Total time: {elapsed_time/60:.1f} minutes")
    print(f"Best winrate: {best_winrate*100:.1f}%")
    
    # Save final model
    torch.save({
        'episode': episode + 1,
        'model_state_dict': agent.policy_net.state_dict(),
        'optimizer_state_dict': agent.optimizer.state_dict(),
        'epsilon': epsilon,
        'episode_rewards': episode_rewards,
    }, FINAL_MODEL_PATH)
    print(f"\nFinal model saved to: {FINAL_MODEL_PATH}")
    print(f"Best model saved to: {BEST_MODEL_PATH}")
    
    # ============================
    # FINAL EVALUATION
    # ============================
    print(f"\n{'='*60}")
    print("FINAL EVALUATION (100 games)")
    print(f"{'='*60}")
    
    # Load best model
    checkpoint = torch.load(BEST_MODEL_PATH)
    agent.policy_net.load_state_dict(checkpoint['model_state_dict'])
    
    final_results = evaluate_agent(agent, num_games=100, verbose=False)
    
    print(f"\n🏆 Final Results:")
    print(f"   Winrate: {final_results['winrate']*100:.1f}% ({final_results['wins']}/100)")
    print(f"   Avg steps: {final_results['avg_steps']:.1f}")
    print(f"   Avg LP diff: {final_results['avg_lp_diff']:+.0f}")
    
    if final_results['winrate'] >= TARGET_WINRATE:
        print(f"\n✅ SUCCESS! Agent achieved {final_results['winrate']*100:.1f}% winrate!")
    else:
        print(f"\n⚠️  Target not reached. Current: {final_results['winrate']*100:.1f}%, Target: {TARGET_WINRATE*100:.0f}%")
        print("   Consider training longer or adjusting hyperparameters.")
    
    print(f"\n{'='*60}\n")
    
    return agent, final_results


# ============================
# DEMO GAME
# ============================
def demo_trained_agent(model_path: str = BEST_MODEL_PATH):
    """Play a demo game with trained agent."""
    
    print("=" * 60)
    print("DEMO GAME - Trained Agent vs Random Bot")
    print("=" * 60)
    
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    env = YugiohEnv(opponent_policy=heuristic_bot_policy, use_real_cards=True, max_turns=100)
    action_size = env.action_space.n
    
    agent = DQNAgent_Embeddings(
        num_cards=NUM_CARDS,
        numeric_state_dim=NUMERIC_STATE_DIM,
        num_card_positions=MAX_CARD_IDS,
        action_size=action_size,
        device=device,
        card_embedding_dim=CARD_EMBEDDING_DIM,
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    agent.policy_net.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Model loaded from: {model_path}")
    print(f"Trained winrate: {checkpoint.get('winrate', 'N/A')}")
    print("=" * 60)
    
    # Play game
    obs, info = env.reset()
    numeric_state, card_ids = encode_state_with_ids(env.board, 0)
    done = False
    steps = 0
    
    while not done and steps < MAX_STEPS:
        if env.done:
            break
        
        legal_actions = env._get_legal_actions()
        if not legal_actions:
            break
        
        action = agent.select_action(numeric_state, card_ids, legal_actions, epsilon=0.0)
        action_info = decode_action(action)
        
        print(f"\nStep {steps+1} | Phase: {env.board.phase.value}")
        print(f"  Agent action: {action_info['type']}")
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
        
        if not done:
            numeric_state, card_ids = encode_state_with_ids(env.board, 0)
    
    # Result
    agent_lp = env.board.players[0].life_points
    opp_lp = env.board.players[1].life_points
    
    print(f"\n{'='*60}")
    print("GAME OVER")
    print(f"{'='*60}")
    print(f"Steps: {steps}")
    print(f"Agent LP: {agent_lp}")
    print(f"Opponent LP: {opp_lp}")
    print(f"Result: {'WIN' if agent_lp > opp_lp else 'LOSS'}")
    print(f"{'='*60}")
    
    env.close()


# ============================
# MAIN
# ============================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train DQN with embeddings for Yu-Gi-Oh!")
    parser.add_argument("--demo", action="store_true", help="Play demo game with trained model")
    parser.add_argument("--eval", action="store_true", help="Evaluate trained model")
    parser.add_argument("--model", type=str, default=BEST_MODEL_PATH, help="Model path for demo/eval")
    
    args = parser.parse_args()
    
    if args.demo:
        demo_trained_agent(args.model)
    elif args.eval:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        env = YugiohEnv(opponent_policy=RandomBot(), use_real_cards=True)
        agent = DQNAgent_Embeddings(
            num_cards=NUM_CARDS,
            numeric_state_dim=NUMERIC_STATE_DIM,
            num_card_positions=MAX_CARD_IDS,
            action_size=env.action_space.n,
            device=device,
            card_embedding_dim=CARD_EMBEDDING_DIM,
        )
        checkpoint = torch.load(args.model, map_location=device)
        agent.policy_net.load_state_dict(checkpoint['model_state_dict'])
        
        results = evaluate_agent(agent, num_games=100, verbose=True)
        print(f"\n{'='*60}")
        print(f"Final winrate: {results['winrate']*100:.1f}%")
        print(f"{'='*60}")
    else:
        train()
