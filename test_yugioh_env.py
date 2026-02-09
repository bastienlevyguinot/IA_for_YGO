"""
Test script for Yu-Gi-Oh Gym environment.

Runs a few episodes to verify:
- Environment setup works
- Actions are legal
- Episodes terminate correctly
- Observation/action spaces are correct
"""

import random
import numpy as np
from yugioh_env import YugiohEnv, encode_state, decode_action
from yugioh_bot import heuristic_bot_policy, random_bot_policy


def test_basic_episode(seed=42, max_steps=1000, verbose=True):
    """Run one episode with random agent vs heuristic bot."""
    env = YugiohEnv(opponent_policy=heuristic_bot_policy)
    obs, info = env.reset(seed=seed)
    
    if verbose:
        print(f"=== Test Episode (seed={seed}) ===")
        print(f"Observation shape: {obs.shape}")
        print(f"Initial legal actions: {len(info['legal_actions'])}")
    
    done = False
    steps = 0
    total_reward = 0.0
    
    while not done and steps < max_steps:
        legal = info["legal_actions"]
        if not legal:
            if verbose:
                print(f"No legal actions at step {steps}")
            break
        
        # Random agent
        action = random.choice(legal)
        
        if verbose and steps < 5:
            decoded = decode_action(action)
            print(f"Step {steps}: action={action} ({decoded['type']})")
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        steps += 1
    
    if verbose:
        print(f"\n=== Episode Summary ===")
        print(f"Steps: {steps}")
        print(f"Total reward: {total_reward:.3f}")
        print(f"Terminated: {terminated}")
        print(f"Truncated: {truncated}")
        if "winner" in info:
            winner_name = "Agent" if info["winner"] == 0 else "Bot"
            print(f"Winner: Player {info['winner']} ({winner_name})")
        if "reason" in info:
            print(f"Reason: {info['reason']}")
    
    return {
        "steps": steps,
        "reward": total_reward,
        "terminated": terminated,
        "truncated": truncated,
        "winner": info.get("winner"),
    }


def test_multiple_episodes(n_episodes=5):
    """Run multiple episodes and collect statistics."""
    print(f"\n=== Running {n_episodes} episodes ===\n")
    
    results = []
    for i in range(n_episodes):
        print(f"\n--- Episode {i+1}/{n_episodes} ---")
        result = test_basic_episode(seed=42+i, verbose=False)
        results.append(result)
        
        winner_str = f"Player {result['winner']}" if result['winner'] is not None else "Draw/Timeout"
        print(f"Steps: {result['steps']}, Reward: {result['reward']:.2f}, Winner: {winner_str}")
    
    # Statistics
    print(f"\n=== Statistics ===")
    avg_steps = np.mean([r["steps"] for r in results])
    avg_reward = np.mean([r["reward"] for r in results])
    agent_wins = sum(1 for r in results if r.get("winner") == 0)
    bot_wins = sum(1 for r in results if r.get("winner") == 1)
    
    print(f"Average steps: {avg_steps:.1f}")
    print(f"Average reward: {avg_reward:.3f}")
    print(f"Agent wins: {agent_wins}/{n_episodes}")
    print(f"Bot wins: {bot_wins}/{n_episodes}")
    
    return results


def test_action_space():
    """Verify action space and decoding."""
    print("\n=== Testing Action Space ===")
    from yugioh_env import NUM_ACTIONS
    
    print(f"Total actions: {NUM_ACTIONS}")
    
    # Test a few action decodings
    test_actions = [0, 1, 10, 20, 30, 40, 50, 55, 60, 80]
    for action in test_actions:
        decoded = decode_action(action)
        print(f"Action {action}: {decoded}")


def test_observation_encoding():
    """Verify observation encoding."""
    print("\n=== Testing Observation Encoding ===")
    env = YugiohEnv()
    obs, info = env.reset(seed=42)
    
    print(f"Observation shape: {obs.shape}")
    print(f"Min value: {obs.min():.3f}")
    print(f"Max value: {obs.max():.3f}")
    print(f"Mean value: {obs.mean():.3f}")
    print(f"Sample obs[:20]: {obs[:20]}")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Yu-Gi-Oh Environment Test Suite")
    print("=" * 60)
    
    # Test 1: Action space
    test_action_space()
    
    # Test 2: Observation encoding
    test_observation_encoding()
    
    # Test 3: Single episode (verbose)
    test_basic_episode(seed=42, verbose=True)
    
    # Test 4: Multiple episodes
    test_multiple_episodes(n_episodes=5)
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
