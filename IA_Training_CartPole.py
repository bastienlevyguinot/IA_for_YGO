"""
DQN training on CartPole.

This script supports both:
- gymnasium (new API: reset -> (obs, info), step -> (obs, reward, terminated, truncated, info))
- gym (older API: reset -> obs, step -> (obs, reward, done, info))
"""

import os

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

import math # not used yet
import random
import matplotlib.pyplot as plt
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# --- 1. CONFIGURATION ---
ENV_NAME = "CartPole-v1"
GAMMA = 0.99           # Importance des récompenses futures (0.99 = on pense long terme)
LEARNING_RATE = 1e-3   # Vitesse d'apprentissage
BATCH_SIZE = 64        # Combien d'expériences on relit à la fois pour apprendre
MEMORY_SIZE = 10000    # Mémoire du robot
EPSILON_START = 1.0    # 100% exploration au début
EPSILON_END = 0.01     # 1% exploration à la fin
EPSILON_DECAY = 0.995  # Vitesse de réduction de l'exploration

# Détection si on a une carte graphique (GPU) ou juste le processeur (CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. LE CERVEAU (Réseau de Neurones) ---
class DQN(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        # Un réseau simple : Entrée -> 128 neurones -> 128 neurones -> Sortie
        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, n_actions)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)

# --- 3. L'AGENT (Celui qui joue et apprend) ---
class Agent:
    def __init__(self, env):
        self.env = env
        self.n_observations = env.observation_space.shape[0] # 4 valeurs (Position, Vitesse...)
        self.n_actions = env.action_space.n                 # 2 actions (Gauche, Droite)
        
        # Le cerveau qui joue
        self.policy_net = DQN(self.n_observations, self.n_actions).to(device)
        # Le cerveau "cible" (pour la stabilité mathématique)
        self.target_net = DQN(self.n_observations, self.n_actions).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.epsilon = EPSILON_START

    def select_action(self, state):
        # Stratégie Epsilon-Greedy : Parfois on explore (hasard), parfois on exploite (IA)
        if random.random() < self.epsilon:
            return self.env.action_space.sample() # Hasard
        else:
            with torch.no_grad():
                # On demande au cerveau : "Quelle action a la meilleure valeur Q ?"
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                return self.policy_net(state_tensor).argmax().item()

    def remember(self, state, action, reward, next_state, done):
        # On stocke l'expérience dans la mémoire
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        # L'ÉTAPE D'APPRENTISSAGE : On relit des souvenirs et on s'entraîne
        if len(self.memory) < BATCH_SIZE:
            return # Pas assez de souvenirs pour apprendre

        batch = random.sample(self.memory, BATCH_SIZE)
        
        # On prépare les données pour PyTorch
        states, actions, rewards, next_states, dones = zip(*batch)
        # Convert to numpy arrays first (much faster than tensor-from-list-of-arrays)
        states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device)
        actions = torch.as_tensor(np.asarray(actions), dtype=torch.int64, device=device).unsqueeze(1)
        rewards = torch.as_tensor(np.asarray(rewards), dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.as_tensor(np.asarray(next_states), dtype=torch.float32, device=device)
        dones = torch.as_tensor(np.asarray(dones), dtype=torch.float32, device=device).unsqueeze(1)

        # Prédiction actuelle
        current_q_values = self.policy_net(states).gather(1, actions)
        
        # Prédiction future (Target)
        next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
        expected_q_values = rewards + (GAMMA * next_q_values * (1 - dones))

        # Calcul de l'erreur (Loss) et mise à jour des neurones
        loss = nn.MSELoss()(current_q_values, expected_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # On réduit l'exploration petit à petit
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

# --- 4. BOUCLE PRINCIPALE (Entraînement) ---
if __name__ == "__main__":
    # Quick knobs via env vars:
    # - EPISODES=50     (default: 500)
    # - RENDER=1        (enables render_mode="human")
    # - PLOT=0          (disable plot at the end; useful in headless runs)
    episodes = int(os.environ.get("EPISODES", "500"))
    render = os.environ.get("RENDER", "0") == "1"
    plot_enabled = os.environ.get("PLOT", "1") == "1"

    env = gym.make(ENV_NAME, render_mode="human") if render else gym.make(ENV_NAME)
    agent = Agent(env)
    
    scores = [] # used for plotting

    print(f"Début de l'entraînement... (API: {_GYM_API})")
    
    for e in range(episodes):
        reset_out = env.reset()
        state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        score = 0
        done = False
        
        while not done:
            # 1. Choisir une action
            action = agent.select_action(state)
            
            # 2. Jouer l'action
            step_out = env.step(action)
            if isinstance(step_out, tuple) and len(step_out) == 5:
                next_state, reward, terminated, truncated, _ = step_out
                done = terminated or truncated
            else:
                next_state, reward, done, _ = step_out
                terminated, truncated = done, False
            
            # 3. Mémoriser
            # Astuce : Si le bâton tombe (terminated), la récompense est mauvaise (-10)
            if terminated: reward = -10 
            agent.remember(state, action, reward, next_state, done)
            
            # 4. Apprendre
            agent.replay()
            
            state = next_state
            score += 1

        # Mise à jour du réseau cible de temps en temps
        if e % 10 == 0:
            agent.update_target_network()
            
        scores.append(score)
        print(f"Épisode {e+1}/{episodes} | Score: {score} | Epsilon: {agent.epsilon:.2f}")

        # Si l'IA tient 500 images, c'est considéré comme "résolu"
        if score >= 500: 
            print(">>> Victoire ! L'IA sait tenir le bâton !")
            break

    env.close()
    
    # Afficher (ou sauvegarder) le graphique de progression
    if plot_enabled:
        plt.plot(scores)
        plt.xlabel("Épisode")
        plt.ylabel("Score (Temps de survie)")
        try:
            plt.show()
        except Exception:
            out_path = os.path.join(os.path.dirname(__file__), ".cache", "scores.png")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"Plot sauvegardé dans: {out_path}")