"""
Simple test for real cards - just one episode.
"""

import random
from yugioh_env import YugiohEnv
from yugioh_bot import heuristic_bot_policy

# Test with real cards
print("Creating environment with REAL CARDS...")
env = YugiohEnv(opponent_policy=heuristic_bot_policy, max_turns=100, use_real_cards=True)

print("Episode 1...")
obs, info = env.reset(seed=42)
print(f"  env.done after reset: {env.done}")

done = False
steps = 0
while not done and steps < 1000:  # Run until done or 1000 steps
    legal = info.get("legal_actions", [])
    if not legal:
        break
    
    action = random.choice(legal)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    steps += 1
    
    if steps % 100 == 0:
        print(f"  Step {steps}, env.done={env.done}, done={done}")

print(f"Episode 1 finished: {steps} steps, done={done}, env.done={env.done}")

# Try episode 2
print("\nEpisode 2...")
print(f"  env.done BEFORE reset: {env.done}")
obs, info = env.reset(seed=43)
print(f"  env.done AFTER reset: {env.done}")

done = False
steps = 0
while not done and steps < 100:
    legal = info.get("legal_actions", [])
    if not legal:
        break
    
    action = random.choice(legal)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    steps += 1
    
    if steps % 20 == 0:
        print(f"  Step {steps}, env.done={env.done}, done={done}")

print(f"Episode 2 finished: {steps} steps, done={done}, env.done={env.done}")
print("\n✅ Test passed!")
