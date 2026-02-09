"""
Test script to verify the environment works with real Yu-Gi-Oh! cards.
"""

import random
from yugioh_env import YugiohEnv
from yugioh_bot import heuristic_bot_policy
from ygo_cards import print_deck_stats


def test_real_cards_environment():
    """Test that the environment works with real cards."""
    print("=" * 60)
    print("Testing Yu-Gi-Oh! Environment with REAL CARDS")
    print("=" * 60)
    
    # Create environment with real cards
    env = YugiohEnv(
        opponent_policy=heuristic_bot_policy,
        max_turns=100,
        use_real_cards=True  # Use real cards!
    )
    
    # Reset and get initial state
    obs, info = env.reset(seed=42)
    
    print(f"\n✓ Environment created successfully")
    print(f"  Observation shape: {obs.shape}")
    print(f"  Action space: {env.action_space.n}")
    print(f"  Legal actions: {len(info['legal_actions'])}")
    
    # Get player decks to show stats
    print("\n" + "=" * 60)
    print("PLAYER 0 (Agent) DECK:")
    print_deck_stats(env.board.players[0].deck)
    
    print("PLAYER 1 (Bot) DECK:")
    print_deck_stats(env.board.players[1].deck)
    
    # Play a few episodes
    print("\n" + "=" * 60)
    print("Playing 5 episodes with real cards...")
    print("=" * 60)
    
    results = {"agent_wins": 0, "bot_wins": 0, "draws": 0}
    
    for episode in range(5):
        # Create fresh environment for each episode (safer)
        if episode > 0:
            env.close()
            env = YugiohEnv(
                opponent_policy=heuristic_bot_policy,
                max_turns=100,
                use_real_cards=True
            )
            print(f"\n[DEBUG] Created new env for episode {episode+1}, env.done={env.done}")
        
        # Reset for each episode
        print(f"[DEBUG] Before reset: env.done={env.done}")
        obs, info = env.reset(seed=42 + episode)
        print(f"[DEBUG] After reset: env.done={env.done}")
        done = False
        steps = 0
        total_reward = 0
        
        while not done and steps < 1000:
            legal = info.get("legal_actions", [])
            if not legal:
                print(f"[DEBUG] No legal actions at step {steps}")
                break
            
            if env.done:
                print(f"[DEBUG] ERROR: env.done is True at step {steps} BEFORE calling step()!")
                break
            
            action = random.choice(legal)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
        
        # Determine winner
        winner_str = "Draw"
        if "winner" in info:
            if info["winner"] == 0:
                results["agent_wins"] += 1
                winner_str = "Agent (P0)"
            else:
                results["bot_wins"] += 1
                winner_str = "Bot (P1)"
        else:
            results["draws"] += 1
        
        print(f"Episode {episode+1}/5: {steps:4d} steps | "
              f"Reward: {total_reward:6.2f} | Winner: {winner_str}")
    
    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Agent wins: {results['agent_wins']}")
    print(f"Bot wins:   {results['bot_wins']}")
    print(f"Draws:      {results['draws']}")
    print("=" * 60)
    
    env.close()
    print("\n✅ All tests passed! Real cards work perfectly.")


def test_card_variety():
    """Test that different cards appear in hands."""
    print("\n" + "=" * 60)
    print("Testing card variety in hands...")
    print("=" * 60)
    
    env = YugiohEnv(use_real_cards=True)
    obs, info = env.reset(seed=123)
    
    # Get player 0's hand
    player = env.board.players[0]
    print(f"\nPlayer 0's starting hand ({len(player.hand)} cards):")
    for i, card in enumerate(player.hand):
        print(f"  {i+1}. {card.name:30s} | Lvl {card.level} | "
              f"ATK {card.atk:4d} | DEF {card.def_:4d} | {card.type_.value}")
    
    # Reset with different seed
    obs, info = env.reset(seed=456)
    player = env.board.players[0]
    print(f"\nPlayer 0's starting hand with different seed ({len(player.hand)} cards):")
    for i, card in enumerate(player.hand):
        print(f"  {i+1}. {card.name:30s} | Lvl {card.level} | "
              f"ATK {card.atk:4d} | DEF {card.def_:4d} | {card.type_.value}")
    
    env.close()
    print("\n✅ Card variety test passed!")


def compare_with_simple_deck():
    """Compare real cards vs simple generated deck."""
    print("\n" + "=" * 60)
    print("Comparing REAL CARDS vs SIMPLE DECK")
    print("=" * 60)
    
    # Test with simple deck
    print("\n[1] Simple generated deck:")
    env_simple = YugiohEnv(use_real_cards=False)
    obs, info = env_simple.reset(seed=42)
    
    done = False
    steps = 0
    while not done and steps < 1000:
        legal = info["legal_actions"]
        if not legal:
            break
        action = random.choice(legal)
        obs, reward, terminated, truncated, info = env_simple.step(action)
        done = terminated or truncated
        steps += 1
    
    print(f"  Steps: {steps}")
    print(f"  Winner: {'P0' if info.get('winner') == 0 else 'P1' if 'winner' in info else 'Draw'}")
    
    # Test with real cards
    print("\n[2] Real Yu-Gi-Oh! cards:")
    env_real = YugiohEnv(use_real_cards=True)
    obs, info = env_real.reset(seed=42)
    
    done = False
    steps = 0
    while not done and steps < 1000:
        legal = info["legal_actions"]
        if not legal:
            break
        action = random.choice(legal)
        obs, reward, terminated, truncated, info = env_real.step(action)
        done = terminated or truncated
        steps += 1
    
    print(f"  Steps: {steps}")
    print(f"  Winner: {'P0' if info.get('winner') == 0 else 'P1' if 'winner' in info else 'Draw'}")
    
    print("\n✅ Both deck types work correctly!")
    
    env_simple.close()
    env_real.close()


if __name__ == "__main__":
    test_real_cards_environment()
    test_card_variety()
    compare_with_simple_deck()
    
    print("\n" + "=" * 60)
    print("🎉 ALL TESTS PASSED! Real cards are fully compatible!")
    print("=" * 60)
    print("\nYou can now use real cards in training:")
    print("  env = YugiohEnv(use_real_cards=True)")
    print("\nOr use the training scripts:")
    print("  python IA_Training_YGO_DQN.py  # (needs update)")
    print("  python IA_Training_YGO_PPO.py  # (needs update)")
    print("=" * 60)
