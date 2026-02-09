"""
DQN training on LunarLander.

Supports both:
- gymnasium (new API: reset -> (obs, info), step -> (obs, reward, terminated, truncated, info))
- gym (older API: reset -> obs, step -> (obs, reward, done, info))

LunarLander needs Box2D. Install with: gymnasium[box2d]
"""

import os
import random
from collections import deque

# Ensure Matplotlib can write its config/cache somewhere writable (some systems have a non-writable ~/.matplotlib)
if "MPLCONFIGDIR" not in os.environ:
    _mpl_dir = os.path.join(os.path.dirname(__file__), ".cache", "matplotlib")
    os.makedirs(_mpl_dir, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = _mpl_dir

try:
    import gymnasium as gym
    _GYM_API = "gymnasium"
except ModuleNotFoundError:  # pragma: no cover
    import gym
    _GYM_API = "gym"

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim


# --- 1. CONFIGURATION ---
# Gymnasium uses LunarLander-v3; classic gym often uses LunarLander-v2.
ENV_NAME = os.environ.get("ENV_NAME", "LunarLander-v3")

GAMMA = 0.99
LEARNING_RATE = 5e-4
BATCH_SIZE = 128
MEMORY_SIZE = 100_000

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.999

TARGET_UPDATE_EPISODES = 10
GRAD_CLIP_NORM = 10.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 2. LE CERVEAU (Réseau de Neurones) ---
class DQN(nn.Module):
    def __init__(self, n_observations: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_observations, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --- 3. L'AGENT ---
class Agent:
    def __init__(self, env):
        self.env = env
        self.n_observations = int(env.observation_space.shape[0])  # LunarLander: 8
        self.n_actions = int(env.action_space.n)  # LunarLander: 4

        self.policy_net = DQN(self.n_observations, self.n_actions).to(device)
        self.target_net = DQN(self.n_observations, self.n_actions).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.epsilon = EPSILON_START

        # Huber loss (souvent plus stable que MSE pour DQN)
        self.loss_fn = nn.SmoothL1Loss()

    def select_action(self, state):
        if random.random() < self.epsilon:
            return self.env.action_space.sample()
        with torch.no_grad():
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            return int(self.policy_net(state_tensor).argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        if len(self.memory) < BATCH_SIZE:
            return

        batch = random.sample(self.memory, BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device)
        actions = torch.as_tensor(np.asarray(actions), dtype=torch.int64, device=device).unsqueeze(1)
        rewards = torch.as_tensor(np.asarray(rewards), dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.as_tensor(np.asarray(next_states), dtype=torch.float32, device=device)
        dones = torch.as_tensor(np.asarray(dones), dtype=torch.float32, device=device).unsqueeze(1)

        # Q(s,a) selon policy
        current_q_values = self.policy_net(states).gather(1, actions)

        # y = r + gamma * max_a' Q_target(s', a')  (si pas terminal)
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
            expected_q_values = rewards + (GAMMA * next_q_values * (1 - dones))

        loss = self.loss_fn(current_q_values, expected_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=GRAD_CLIP_NORM)
        self.optimizer.step()

        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())


def _make_env(render: bool):
    # Try common env ids depending on gym/gymnasium versions
    tried = []
    for env_id in [ENV_NAME, "LunarLander-v3", "LunarLander-v2"]:
        if env_id in tried:
            continue
        tried.append(env_id)
        try:
            if render:
                return gym.make(env_id, render_mode="human")
            return gym.make(env_id)
        except Exception:
            continue
    raise RuntimeError(f"Impossible de créer l'environnement. IDs essayés: {tried}")


if __name__ == "__main__":
    # Quick knobs via env vars:
    # - EPISODES=1000 (default: 1500)
    # - RENDER=1      (render_mode="human")
    # - PLOT=0        (disable plot at the end)
    episodes = int(os.environ.get("EPISODES", "1500"))
    render = os.environ.get("RENDER", "0") == "1"
    plot_enabled = os.environ.get("PLOT", "1") == "1"

    env = _make_env(render=render)
    agent = Agent(env)

    scores = []
    last_100 = deque(maxlen=100)

    print(f"Début de l'entraînement LunarLander... (API: {_GYM_API}, ENV: {env.spec.id})")

    for e in range(episodes):
        reset_out = env.reset()
        state = reset_out[0] if isinstance(reset_out, tuple) else reset_out

        score = 0.0
        done = False
        landed_printed = False

        while not done:
            action = agent.select_action(state)
            step_out = env.step(action)

            if isinstance(step_out, tuple) and len(step_out) == 5:
                next_state, reward, terminated, truncated, _ = step_out
                done = terminated or truncated
            else:
                next_state, reward, done, _ = step_out

            # LunarLander observation: last 2 values are leg contact flags (0.0 or 1.0).
            # If both are 1, the lander is (at least) touching down with both legs.
            if not landed_printed:
                try:
                    if float(next_state[-2]) > 0.5 and float(next_state[-1]) > 0.5:
                        print("LANDED (both legs contact)")
                        landed_printed = True
                except Exception:
                    # If observation isn't indexable for some reason, ignore.
                    pass

            agent.remember(state, action, reward, next_state, done)
            agent.replay()

            state = next_state
            score += float(reward)

        if e % TARGET_UPDATE_EPISODES == 0:
            agent.update_target_network()

        scores.append(score)
        last_100.append(score)
        avg_100 = float(np.mean(last_100))
        print(
            f"Épisode {e+1}/{episodes} | Score: {score:7.2f} | Moy(100): {avg_100:7.2f} | Epsilon: {agent.epsilon:.2f}"
        )

        # “Solved” heuristic: average of last 100 episodes >= 200
        if len(last_100) == 100 and avg_100 >= 200.0:
            print(">>> Résolu ! Moyenne sur 100 épisodes >= 200.")
            break

    env.close()

    if plot_enabled:
        plt.plot(scores)
        plt.xlabel("Épisode")
        plt.ylabel("Score (somme des rewards)")
        try:
            plt.show()
        except Exception:
            out_path = os.path.join(os.path.dirname(__file__), ".cache", "lunarlander_scores.png")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"Plot sauvegardé dans: {out_path}")
