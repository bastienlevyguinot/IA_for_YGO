"""
Bot opponent policies for Yu-Gi-Oh environment.

Provides simple heuristic/random bots to train against.
"""

import random
import numpy as np
from typing import List


def random_bot_policy(obs: np.ndarray, legal_actions: List[int]) -> int:
    """
    Completely random bot: picks a random legal action.
    
    Args:
        obs: current observation (unused)
        legal_actions: list of legal action indices
    
    Returns:
        action index
    """
    if not legal_actions:
        return 0  # fallback (should not happen)
    return random.choice(legal_actions)


def heuristic_bot_policy(obs: np.ndarray, legal_actions: List[int]) -> int:
    """
    Simple heuristic bot with basic strategy:
    - Prioritize summoning monsters
    - Attack when possible
    - End phase when no better action
    
    Args:
        obs: current observation
        legal_actions: list of legal action indices
    
    Returns:
        action index
    """
    from yugioh_env import (
        ACTION_END_PHASE,
        ACTION_SUMMON_ATK_START,
        ACTION_ATTACK_DIRECT_START,
        ACTION_ATTACK_MONSTER_START,
        decode_action,
    )
    
    if not legal_actions:
        return ACTION_END_PHASE
    
    # Priority 1: Summon monsters if possible
    summon_actions = [a for a in legal_actions if ACTION_SUMMON_ATK_START <= a < ACTION_SUMMON_ATK_START + 10]
    if summon_actions:
        return random.choice(summon_actions)
    
    # Priority 2: Attack (direct > monster)
    direct_attacks = [a for a in legal_actions if ACTION_ATTACK_DIRECT_START <= a < ACTION_ATTACK_DIRECT_START + 5]
    if direct_attacks:
        return random.choice(direct_attacks)
    
    monster_attacks = [a for a in legal_actions if ACTION_ATTACK_MONSTER_START <= a < ACTION_ATTACK_MONSTER_START + 25]
    if monster_attacks:
        return random.choice(monster_attacks)
    
    # Priority 3: Set spell/traps (future: activate them)
    # For now, just end phase
    
    # Default: end phase or pass
    if ACTION_END_PHASE in legal_actions:
        return ACTION_END_PHASE
    
    return random.choice(legal_actions)


# Alias for convenience
default_bot = heuristic_bot_policy


if __name__ == "__main__":
    # Quick test
    from yugioh_env import YugiohEnv
    
    env = YugiohEnv(opponent_policy=heuristic_bot_policy)
    obs, info = env.reset(seed=42)
    
    print("Testing bot policies...")
    done = False
    steps = 0
    max_steps = 500
    
    while not done and steps < max_steps:
        legal = info["legal_actions"]
        if not legal:
            break
        
        # Agent uses random for this test
        action = random.choice(legal)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
        
        if steps % 50 == 0:
            print(f"Step {steps}: reward={reward:.3f}, legal_actions={len(info.get('legal_actions', []))}")
    
    print(f"\nEpisode finished in {steps} steps")
    if "winner" in info:
        print(f"Winner: Player {info['winner']} ({'Agent' if info['winner'] == 0 else 'Bot'})")
    else:
        print(f"Reason: {info.get('reason', 'unknown')}")
