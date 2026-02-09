# 🎮 Yu-Gi-Oh! RL Training Guide

This guide explains how to train agents to play Yu-Gi-Oh! using two different algorithms.

---

## 📊 Algorithm Comparison

| Feature | DQN | PPO (Recommended) |
|---------|-----|-------------------|
| **Type** | Value-based | Policy-based |
| **Complexity** | Simple (custom) | Medium (library) |
| **Performance** | Good | Excellent |
| **Training Speed** | Medium | Fast |
| **Stability** | Can be unstable | Very stable |
| **Large Action Space** | Struggles | Handles well |
| **Action Masking** | Manual | Built-in (sb3-contrib) |
| **Logging** | Matplotlib | TensorBoard |
| **GPU Support** | Yes | Yes |

**Recommendation**: Start with DQN to learn, then switch to PPO for better results.

---

## 1️⃣ DQN Training

### Installation (already done)
```bash
pip install -r requirements.txt
```

### Quick Start
```bash
# Train for 2000 episodes (~30 minutes on CPU)
python IA_Training_YGO_DQN.py

# Train for more episodes
EPISODES=5000 python IA_Training_YGO_DQN.py

# Disable plotting
EPISODES=1000 PLOT=false python IA_Training_YGO_DQN.py
```

### Hyperparameters
Edit these in `IA_Training_YGO_DQN.py`:
```python
GAMMA = 0.99              # Discount factor
LEARNING_RATE = 1e-4      # Learning rate
BATCH_SIZE = 128          # Batch size
MEMORY_SIZE = 50_000      # Replay buffer
EPSILON_START = 1.0       # Initial exploration
EPSILON_END = 0.05        # Final exploration
EPSILON_DECAY = 0.9975    # Decay rate
TARGET_UPDATE_EPISODES = 5  # Target network update
```

### Output Files
- `yugioh_dqn_final.pth` - Final model
- `yugioh_dqn_ep100.pth`, `yugioh_dqn_ep200.pth`, ... - Checkpoints
- `yugioh_dqn_training.png` - Training curves

### Using a Trained Model
```python
import torch
from IA_Training_YGO_DQN import DQN, DQNAgent
from yugioh_env import YugiohEnv

# Load model
agent = DQNAgent(state_size=170, action_size=85)
agent.policy_net.load_state_dict(torch.load("yugioh_dqn_final.pth"))
agent.epsilon = 0.0  # No exploration

# Play
env = YugiohEnv()
obs, info = env.reset()
done = False

while not done:
    legal = info["legal_actions"]
    action = agent.select_action(obs, legal)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

---

## 2️⃣ PPO Training (Recommended)

### Installation
```bash
pip install stable-baselines3 sb3-contrib tensorboard
```

### Quick Start
```bash
# Train for 1M timesteps (~2-4 hours on CPU, 30-60 min on GPU)
python IA_Training_YGO_PPO.py

# Train for fewer timesteps (faster testing)
TIMESTEPS=100_000 python IA_Training_YGO_PPO.py

# Evaluate trained model
python IA_Training_YGO_PPO.py eval

# Play demo game with visualization
python IA_Training_YGO_PPO.py play
```

### Monitor Training (Real-time)
```bash
# In another terminal
tensorboard --logdir ./tensorboard_ppo/

# Then open: http://localhost:6006
```

### Hyperparameters
Edit these in `IA_Training_YGO_PPO.py`:
```python
learning_rate=3e-4,    # Learning rate
n_steps=2048,          # Steps per update
batch_size=64,         # Minibatch size
n_epochs=10,           # Training epochs per update
gamma=0.99,            # Discount factor
gae_lambda=0.95,       # GAE parameter
clip_range=0.2,        # PPO clip range
ent_coef=0.01,         # Entropy (exploration)
```

### Output Files
- `yugioh_ppo_final.zip` - Final model
- `logs_ppo/best_model.zip` - Best model (highest eval reward)
- `logs_ppo/yugioh_ppo_50000_steps.zip`, ... - Checkpoints
- `tensorboard_ppo/` - TensorBoard logs

### Using a Trained Model
```python
from sb3_contrib import MaskablePPO
from yugioh_env import YugiohEnv

# Load model
model = MaskablePPO.load("yugioh_ppo_final.zip")

# Play
env = YugiohEnv()
obs, info = env.reset()
done = False

while not done:
    # Get action mask
    legal = info["legal_actions"]
    mask = [0] * env.action_space.n
    for a in legal:
        mask[a] = 1
    
    # Predict
    action, _ = model.predict(obs, action_masks=mask, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

---

## 🎯 Training Tips

### 1. Start Small
```bash
# Test with 2 episodes to check everything works
EPISODES=2 python IA_Training_YGO_DQN.py

# Or 10k timesteps for PPO
TIMESTEPS=10_000 python IA_Training_YGO_PPO.py
```

### 2. Monitor Progress
- **DQN**: Check `yugioh_dqn_training.png` after training
- **PPO**: Use TensorBoard during training (real-time)

### 3. Adjust Hyperparameters
If training is too slow or unstable:
- Lower `BATCH_SIZE` (faster but less stable)
- Increase `LEARNING_RATE` (faster but risk instability)
- Adjust `EPSILON_DECAY` (DQN) or `ent_coef` (PPO) for more/less exploration

### 4. Use GPU
Training is 5-10x faster on GPU:
```python
# DQN: Already detects GPU automatically
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# PPO: Already detects GPU automatically
device="auto"  # in MaskablePPO()
```

### 5. Resume Training
```python
# DQN: Load checkpoint and continue
agent.policy_net.load_state_dict(torch.load("yugioh_dqn_ep500.pth"))

# PPO: Load model and continue learning
model = MaskablePPO.load("logs_ppo/yugioh_ppo_100000_steps.zip")
model.learn(total_timesteps=900_000)  # Continue for 900k more
```

---

## 📈 Expected Results

### DQN (2000 episodes, ~30 min)
- Initial: Random play, ~0% win rate
- After 500 eps: Learns to summon, ~10-20% win rate
- After 1000 eps: Learns to attack, ~30-40% win rate
- After 2000 eps: Basic strategy, ~40-60% win rate vs heuristic bot

### PPO (1M timesteps, ~2-4 hours)
- Initial: Random play, ~0% win rate
- After 250k: Learns basics, ~20-30% win rate
- After 500k: Solid strategy, ~50-60% win rate
- After 1M: Good player, ~60-80% win rate vs heuristic bot

---

## 🐛 Troubleshooting

### DQN not learning (score stays near 0)
- Increase `MEMORY_SIZE` (more diverse experiences)
- Decrease `EPSILON_DECAY` (explore more)
- Check action masking is working (no -10 penalties)

### PPO not learning
- Check TensorBoard: is reward increasing?
- Try lower `learning_rate` (3e-5 instead of 3e-4)
- Increase `n_steps` (4096 instead of 2048)

### Training too slow
- Use GPU (5-10x speedup)
- Reduce `MAX_STEPS` per episode (DQN)
- Reduce `n_epochs` (PPO)

### Out of memory
- Reduce `BATCH_SIZE` (DQN)
- Reduce `n_steps` or `batch_size` (PPO)
- Use CPU instead of GPU

---

## 🚀 Next Steps

1. **Train baseline**: Run both algorithms to compare
2. **Improve environment**: Add more cards, effects, etc.
3. **Self-play**: Train agent vs itself (advanced)
4. **Curriculum learning**: Start simple, gradually add complexity
5. **AlphaZero**: Implement MCTS + NN for SOTA performance

---

## 📚 Further Reading

- [DQN Paper](https://arxiv.org/abs/1312.5602)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [Stable-Baselines3 Docs](https://stable-baselines3.readthedocs.io/)
- [Action Masking Guide](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html)
