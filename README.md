## IA Training — CartPole (DQN)

### Yu-Gi-Oh! Gym Environment

This repo now includes a full Yu-Gi-Oh! Gym environment for training RL agents:

- **`yugioh_env.py`**: Complete Gym environment with action masking and detailed observations
- **`yugioh_bot.py`**: Bot opponents (random/heuristic)
- **`environment.py`**: Core game logic with Normal Summon and Special Summon support
- **`test_yugioh_env.py`**: Test suite
- **`demo_hand_encoding.py`**: Demo showing hand card encoding
- **`demo_summon_types.py`**: Demo showing Normal Summon vs Special Summon

Run tests and demos:
```bash
python test_yugioh_env.py
python demo_hand_encoding.py
python demo_summon_types.py
```

### Training RL Agents

Two training scripts are available:

#### **Option 1: DQN (Deep Q-Network)** - Custom implementation
```bash
# Train for 2000 episodes
python IA_Training_YGO_DQN.py

# Or configure with environment variables
EPISODES=5000 PLOT=true python IA_Training_YGO_DQN.py
```

**Features:**
- Custom DQN with action masking
- Experience replay
- Target network
- Epsilon-greedy exploration
- Saves checkpoints every 100 episodes

#### **Option 2: PPO (Proximal Policy Optimization)** - Stable-Baselines3 ⭐ Recommended
```bash
# Train for 1M timesteps
python IA_Training_YGO_PPO.py

# Evaluate trained model
python IA_Training_YGO_PPO.py eval

# Play demo game
python IA_Training_YGO_PPO.py play

# Monitor with TensorBoard
tensorboard --logdir ./tensorboard_ppo/
```

**Features:**
- Modern policy-based RL algorithm
- Better for large action spaces
- Action masking via sb3-contrib
- TensorBoard logging
- Automatic checkpointing

### Installation

Create a virtual environment (recommended), then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run

```bash
python3 IA_Training_CartPole.py
```

## IA Training — LunarLander (DQN)

### Run

```bash
python3 IA_Training_LunarLander.py
```

### Notes

- LunarLander requires **Box2D**. It is installed via `gymnasium[box2d]` in `requirements.txt`.
- On macOS, `box2d-py` may need a system `swig` executable:

```bash
brew install swig
```

- To run a quick smoke test:
  - `EPISODES=3 PLOT=0 python3 IA_Training_LunarLander.py`

### Notes

- If you want to **see** the game, change:
  - `env = gym.make(ENV_NAME)`  
  to:
  - `env = gym.make(ENV_NAME, render_mode="human")`
