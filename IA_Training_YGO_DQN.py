"""
Deep Q-Network (DQN) training for Yu-Gi-Oh! environment.

This script trains a DQN agent to play Yu-Gi-Oh using action masking.
Adapted from CartPole/LunarLander scripts with key modifications:
- Action masking (only legal actions selectable)
- Larger action space (85 actions)
- Opponent bot integration
- Custom reward shaping
"""

import os
import random
from collections import deque
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

# Gym/Gymnasium compatibility
try:
    import gymnasium as gym
except ModuleNotFoundError:
    import gym

from yugioh_env import YugiohEnv
from yugioh_bot import heuristic_bot_policy

# Configuration
matplotlib.use('Agg')  # Non-interactive backend
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".cache", "matplotlib"))

# Environment variables for runtime config
EPISODES = int(os.environ.get("EPISODES", "2000"))
RENDER = os.environ.get("RENDER", "false").lower() == "true"
PLOT = os.environ.get("PLOT", "true").lower() == "true"

# Hyperparameters (tuned for Yu-Gi-Oh)
GAMMA = 0.99              # Discount factor
LEARNING_RATE = 1e-4      # Learning rate (lower for stability)
BATCH_SIZE = 128          # Batch size for training
MEMORY_SIZE = 50_000      # Replay buffer size
EPSILON_START = 1.0       # Initial exploration rate
EPSILON_END = 0.05        # Final exploration rate
EPSILON_DECAY = 0.9975    # Decay rate per episode
TARGET_UPDATE_EPISODES = 5  # Update target network frequency
GRAD_CLIP_NORM = 10.0     # Gradient clipping
MAX_STEPS = 1000          # Max steps per episode

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class DQN(nn.Module):
    """Deep Q-Network for Yu-Gi-Oh."""
    
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        # Larger network for complex state space
        self.fc1 = nn.Linear(state_size, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, action_size)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)


class DQNAgent:
    """DQN Agent with action masking support."""
    
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.epsilon = EPSILON_START
        
        # Two networks: policy and target
        self.policy_net = DQN(state_size, action_size).to(device)
        self.target_net = DQN(state_size, action_size).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.criterion = nn.SmoothL1Loss()  # Huber loss for stability
    
    def select_action(self, state, legal_actions):
        """
        Select action using epsilon-greedy with action masking.
        
        Args:
            state: Current observation
            legal_actions: List of legal action indices
        
        Returns:
            Selected action index
        """
        if not legal_actions:
            return 0  # Fallback (should not happen)
        
        # Exploration: random legal action
        if random.random() < self.epsilon:
            return random.choice(legal_actions)
        
        # Exploitation: best legal action according to Q-values
        with torch.no_grad():
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            q_values = self.policy_net(state_tensor).cpu().numpy()[0]
            
            # Mask illegal actions (set Q to -inf)
            masked_q = np.full(self.action_size, -np.inf)
            masked_q[legal_actions] = q_values[legal_actions]
            
            return int(np.argmax(masked_q))
    
    def remember(self, state, action, reward, next_state, done, next_legal_actions):
        """Store experience in replay buffer."""
        self.memory.append((state, action, reward, next_state, done, next_legal_actions))
    
    def replay(self, batch_size):
        """Train on a batch of experiences."""
        if len(self.memory) < batch_size:
            return
        
        # Sample random batch
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones, next_legal_list = zip(*batch)
        
        # Convert to tensors (optimized)
        states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device)
        actions = torch.as_tensor(np.asarray(actions), dtype=torch.int64, device=device).unsqueeze(1)
        rewards = torch.as_tensor(np.asarray(rewards), dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.as_tensor(np.asarray(next_states), dtype=torch.float32, device=device)
        dones = torch.as_tensor(np.asarray(dones), dtype=torch.float32, device=device).unsqueeze(1)
        
        # Current Q-values
        current_q_values = self.policy_net(states).gather(1, actions)
        
        # Next Q-values with action masking
        with torch.no_grad():
            next_q_values_all = self.target_net(next_states)
            next_q_values = torch.zeros(batch_size, device=device)
            
            for i, legal_actions in enumerate(next_legal_list):
                if legal_actions:
                    # Max Q over legal actions only
                    legal_q = next_q_values_all[i, legal_actions]
                    next_q_values[i] = torch.max(legal_q)
                else:
                    next_q_values[i] = 0.0  # Terminal state
        
        next_q_values = next_q_values.unsqueeze(1)
        
        # Target Q-values (Bellman equation)
        expected_q_values = rewards + (GAMMA * next_q_values * (1 - dones))
        
        # Compute loss
        loss = self.criterion(current_q_values, expected_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), GRAD_CLIP_NORM)
        self.optimizer.step()
    
    def update_target_network(self):
        """Copy weights from policy network to target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)


def train():
    """Main training loop."""
    # Initialize environment
    env = YugiohEnv(opponent_policy=heuristic_bot_policy, max_turns=100)
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    print(f"State size: {state_size}")
    print(f"Action size: {action_size}")
    
    # Initialize agent
    agent = DQNAgent(state_size, action_size)
    
    # Training metrics
    scores = []
    avg_scores = []
    epsilons = []
    
    print(f"\nTraining for {EPISODES} episodes...")
    print("=" * 60)
    
    for episode in range(EPISODES):
        reset_out = env.reset()
        state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        info = reset_out[1] if isinstance(reset_out, tuple) and len(reset_out) > 1 else {}
        
        score = 0
        steps = 0
        
        for step in range(MAX_STEPS):
            # Check if env is already done
            if env.done:
                break
            
            # Get legal actions
            legal_actions = info.get("legal_actions", [0, 1])
            
            # Select action
            action = agent.select_action(state, legal_actions)
            
            # Take step
            step_out = env.step(action)
            if len(step_out) == 5:
                next_state, reward, terminated, truncated, info = step_out
                done = terminated or truncated
            else:
                next_state, reward, done, info = step_out
                terminated = done
            
            score += reward
            steps += 1
            
            # Store experience
            next_legal = info.get("legal_actions", [])
            agent.remember(state, action, reward, next_state, done, next_legal)
            
            # Train
            agent.replay(BATCH_SIZE)
            
            state = next_state
            
            if done:
                break
        
        # Update metrics
        scores.append(score)
        avg_score = np.mean(scores[-100:]) if len(scores) >= 100 else np.mean(scores)
        avg_scores.append(avg_score)
        epsilons.append(agent.epsilon)
        
        # Update target network
        if (episode + 1) % TARGET_UPDATE_EPISODES == 0:
            agent.update_target_network()
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Logging
        winner_str = ""
        if "winner" in info:
            winner_str = f"Winner: P{info['winner']}"
        elif "reason" in info:
            winner_str = f"Reason: {info['reason']}"
        
        print(f"Episode {episode+1}/{EPISODES} | "
              f"Score: {score:7.2f} | "
              f"Avg(100): {avg_score:7.2f} | "
              f"Steps: {steps:4d} | "
              f"ε: {agent.epsilon:.4f} | "
              f"{winner_str}")
        
        # Save checkpoint every 100 episodes
        if (episode + 1) % 100 == 0:
            torch.save(agent.policy_net.state_dict(), f"yugioh_dqn_ep{episode+1}.pth")
            print(f"→ Checkpoint saved: yugioh_dqn_ep{episode+1}.pth")
    
    # Save final model
    torch.save(agent.policy_net.state_dict(), "yugioh_dqn_final.pth")
    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Final model saved: yugioh_dqn_final.pth")
    
    # Plot results
    if PLOT:
        plot_results(scores, avg_scores, epsilons)
    
    env.close()


def plot_results(scores, avg_scores, epsilons):
    """Plot training metrics."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Scores
    ax1.plot(scores, alpha=0.3, label='Score per episode')
    ax1.plot(avg_scores, linewidth=2, label='Average score (100 episodes)')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Score')
    ax1.set_title('Yu-Gi-Oh DQN Training - Scores')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Epsilon
    ax2.plot(epsilons, color='orange', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Epsilon')
    ax2.set_title('Exploration Rate (Epsilon Decay)')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    try:
        plt.savefig('yugioh_dqn_training.png', dpi=150)
        print(f"Training plot saved: yugioh_dqn_training.png")
    except Exception as e:
        print(f"Could not save plot: {e}")
    
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    train()
