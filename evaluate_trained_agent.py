"""
Evaluation script for trained Yu-Gi-Oh! agents.

This script loads a trained model and plays multiple games,
collecting detailed statistics for analysis.
"""

import os
import sys
import numpy as np
import torch
from typing import Dict, List
from collections import defaultdict

from yugioh_env import YugiohEnv
from yugioh_bot import heuristic_bot_policy


class GameStats:
    """Stores statistics for a single game."""
    def __init__(self):
        self.winner = None
        self.total_steps = 0
        self.total_turns = 0
        self.agent_actions = defaultdict(int)
        self.agent_final_lp = 0
        self.bot_final_lp = 0
        self.agent_monsters_summoned = 0
        self.agent_attacks_declared = 0
        self.agent_position_changes = 0
        self.reason = None


def evaluate_dqn(model_path: str, n_games: int = 10, use_real_cards: bool = True) -> List[GameStats]:
    """
    Evaluate a trained DQN model.
    
    Args:
        model_path: Path to trained model (.pth file)
        n_games: Number of games to play
        use_real_cards: Whether to use real Yu-Gi-Oh! cards
    
    Returns:
        List of GameStats for each game
    """
    from IA_Training_YGO_DQN import DQNAgent
    
    # Create environment
    env = YugiohEnv(
        opponent_policy=heuristic_bot_policy,
        max_turns=100,
        use_real_cards=use_real_cards
    )
    
    # Load model
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size)
    agent.policy_net.load_state_dict(torch.load(model_path))
    agent.epsilon = 0.0  # No exploration during evaluation
    
    print(f"Loaded DQN model from: {model_path}")
    print(f"Playing {n_games} games...\n")
    
    # Play games
    all_stats = []
    for game_idx in range(n_games):
        stats = GameStats()
        
        obs, info = env.reset(seed=1000 + game_idx)
        done = False
        steps = 0
        
        while not done and steps < 1000:
            # Check if env is done
            if env.done:
                break
            
            legal_actions = info.get("legal_actions", [])
            if not legal_actions:
                break
            
            # Agent selects action
            action = agent.select_action(obs, legal_actions)
            
            # Track action type
            from yugioh_env import decode_action
            action_dict = decode_action(action)
            action_type = action_dict.get("type", "unknown")
            stats.agent_actions[action_type] += 1
            
            if "summon" in action_type or "set" in action_type:
                stats.agent_monsters_summoned += 1
            elif "attack" in action_type:
                stats.agent_attacks_declared += 1
            elif "change_pos" in action_type:
                stats.agent_position_changes += 1
            
            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        # Collect final stats
        stats.total_steps = steps
        stats.total_turns = env.board.turn
        stats.agent_final_lp = env.board.players[0].life_points
        stats.bot_final_lp = env.board.players[1].life_points
        
        if "winner" in info:
            stats.winner = "Agent" if info["winner"] == 0 else "Bot"
        else:
            stats.winner = "Draw"
        
        if "reason" in info:
            stats.reason = info["reason"]
        
        all_stats.append(stats)
        
        # Progress indicator
        print(f"Game {game_idx+1}/{n_games}: {stats.winner:6s} | "
              f"Steps: {stats.total_steps:4d} | Turns: {stats.total_turns:3d} | "
              f"LP: {stats.agent_final_lp:4d} vs {stats.bot_final_lp:4d}")
    
    env.close()
    return all_stats


def evaluate_ppo(model_path: str, n_games: int = 10, use_real_cards: bool = True) -> List[GameStats]:
    """
    Evaluate a trained PPO model.
    
    Args:
        model_path: Path to trained model (.zip file)
        n_games: Number of games to play
        use_real_cards: Whether to use real Yu-Gi-Oh! cards
    
    Returns:
        List of GameStats for each game
    """
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    
    def mask_fn(env):
        legal_actions = env.get_wrapper_attr("legal_actions")
        mask = np.zeros(env.action_space.n, dtype=np.int8)
        if legal_actions:
            mask[legal_actions] = 1
        else:
            mask[:] = 1
        return mask
    
    # Create environment
    base_env = YugiohEnv(
        opponent_policy=heuristic_bot_policy,
        max_turns=100,
        use_real_cards=use_real_cards
    )
    
    # Add legal_actions property
    def get_legal_actions():
        return base_env.info.get("legal_actions", list(range(base_env.action_space.n)))
    base_env.legal_actions = property(lambda self: get_legal_actions())
    
    # Wrap with ActionMasker
    env = ActionMasker(base_env, mask_fn)
    
    # Load model
    model = MaskablePPO.load(model_path)
    
    print(f"Loaded PPO model from: {model_path}")
    print(f"Playing {n_games} games...\n")
    
    # Play games
    all_stats = []
    for game_idx in range(n_games):
        stats = GameStats()
        
        obs = env.reset(seed=1000 + game_idx)
        if isinstance(obs, tuple):
            obs = obs[0]
        
        done = False
        steps = 0
        
        while not done and steps < 1000:
            # Check if base env is done
            if base_env.done:
                break
            
            # Get action mask
            action_masks = env.action_masks()
            
            # Predict action
            action, _ = model.predict(obs, action_masks=action_masks, deterministic=True)
            
            # Track action type
            from yugioh_env import decode_action
            action_dict = decode_action(int(action))
            action_type = action_dict.get("type", "unknown")
            stats.agent_actions[action_type] += 1
            
            if "summon" in action_type or "set" in action_type:
                stats.agent_monsters_summoned += 1
            elif "attack" in action_type:
                stats.agent_attacks_declared += 1
            elif "change_pos" in action_type:
                stats.agent_position_changes += 1
            
            # Take step
            step_result = env.step(action)
            if len(step_result) == 5:
                obs, reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                obs, reward, done, info = step_result
            
            steps += 1
        
        # Collect final stats
        stats.total_steps = steps
        stats.total_turns = base_env.board.turn
        stats.agent_final_lp = base_env.board.players[0].life_points
        stats.bot_final_lp = base_env.board.players[1].life_points
        
        if "winner" in base_env.info:
            stats.winner = "Agent" if base_env.info["winner"] == 0 else "Bot"
        else:
            stats.winner = "Draw"
        
        if "reason" in base_env.info:
            stats.reason = base_env.info["reason"]
        
        all_stats.append(stats)
        
        # Progress indicator
        print(f"Game {game_idx+1}/{n_games}: {stats.winner:6s} | "
              f"Steps: {stats.total_steps:4d} | Turns: {stats.total_turns:3d} | "
              f"LP: {stats.agent_final_lp:4d} vs {stats.bot_final_lp:4d}")
    
    env.close()
    return all_stats


def print_detailed_summary(all_stats: List[GameStats], model_type: str):
    """Print detailed summary of evaluation results."""
    n_games = len(all_stats)
    
    print("\n" + "=" * 80)
    print(f"DETAILED EVALUATION SUMMARY - {model_type.upper()}")
    print("=" * 80)
    
    # Win rates
    agent_wins = sum(1 for s in all_stats if s.winner == "Agent")
    bot_wins = sum(1 for s in all_stats if s.winner == "Bot")
    draws = sum(1 for s in all_stats if s.winner == "Draw")
    
    print(f"\n{'='*80}")
    print(f"WIN RATES (out of {n_games} games)")
    print(f"{'='*80}")
    print(f"  Agent wins:  {agent_wins:2d} ({agent_wins/n_games*100:5.1f}%)")
    print(f"  Bot wins:    {bot_wins:2d} ({bot_wins/n_games*100:5.1f}%)")
    print(f"  Draws:       {draws:2d} ({draws/n_games*100:5.1f}%)")
    
    # Game length statistics
    avg_steps = np.mean([s.total_steps for s in all_stats])
    std_steps = np.std([s.total_steps for s in all_stats])
    avg_turns = np.mean([s.total_turns for s in all_stats])
    
    print(f"\n{'='*80}")
    print(f"GAME LENGTH STATISTICS")
    print(f"{'='*80}")
    print(f"  Average steps per game:  {avg_steps:.1f} ± {std_steps:.1f}")
    print(f"  Average turns per game:  {avg_turns:.1f}")
    print(f"  Min steps:  {min(s.total_steps for s in all_stats)}")
    print(f"  Max steps:  {max(s.total_steps for s in all_stats)}")
    
    # Life points statistics
    agent_lps = [s.agent_final_lp for s in all_stats]
    bot_lps = [s.bot_final_lp for s in all_stats]
    
    print(f"\n{'='*80}")
    print(f"LIFE POINTS STATISTICS")
    print(f"{'='*80}")
    print(f"  Agent final LP:  {np.mean(agent_lps):.0f} ± {np.std(agent_lps):.0f}")
    print(f"  Bot final LP:    {np.mean(bot_lps):.0f} ± {np.std(bot_lps):.0f}")
    print(f"  Average LP diff: {np.mean([s.agent_final_lp - s.bot_final_lp for s in all_stats]):.0f}")
    
    # Action statistics
    all_actions = defaultdict(int)
    for stats in all_stats:
        for action, count in stats.agent_actions.items():
            all_actions[action] += count
    
    total_actions = sum(all_actions.values())
    
    print(f"\n{'='*80}")
    print(f"ACTION DISTRIBUTION (Total: {total_actions} actions)")
    print(f"{'='*80}")
    
    # Sort actions by frequency
    sorted_actions = sorted(all_actions.items(), key=lambda x: x[1], reverse=True)
    for action, count in sorted_actions:
        percentage = count / total_actions * 100
        bar = "█" * int(percentage / 2)
        print(f"  {action:20s}: {count:5d} ({percentage:5.1f}%) {bar}")
    
    # Gameplay statistics
    total_summons = sum(s.agent_monsters_summoned for s in all_stats)
    total_attacks = sum(s.agent_attacks_declared for s in all_stats)
    total_pos_changes = sum(s.agent_position_changes for s in all_stats)
    
    print(f"\n{'='*80}")
    print(f"GAMEPLAY STATISTICS")
    print(f"{'='*80}")
    print(f"  Total monsters summoned:   {total_summons:4d} ({total_summons/n_games:.1f} per game)")
    print(f"  Total attacks declared:    {total_attacks:4d} ({total_attacks/n_games:.1f} per game)")
    print(f"  Total position changes:    {total_pos_changes:4d} ({total_pos_changes/n_games:.1f} per game)")
    
    # Game-by-game breakdown
    print(f"\n{'='*80}")
    print(f"GAME-BY-GAME BREAKDOWN")
    print(f"{'='*80}")
    print(f"{'Game':<6} {'Winner':<8} {'Steps':<7} {'Turns':<7} {'Agent LP':<10} {'Bot LP':<10} {'Summons':<9} {'Attacks':<9}")
    print("-" * 80)
    
    for i, stats in enumerate(all_stats, 1):
        print(f"{i:<6} {stats.winner:<8} {stats.total_steps:<7} {stats.total_turns:<7} "
              f"{stats.agent_final_lp:<10} {stats.bot_final_lp:<10} "
              f"{stats.agent_monsters_summoned:<9} {stats.agent_attacks_declared:<9}")
    
    print("=" * 80)
    
    # Strategic insights
    print(f"\n{'='*80}")
    print(f"STRATEGIC INSIGHTS")
    print(f"{'='*80}")
    
    # Win rate by game length
    short_games = [s for s in all_stats if s.total_steps < 500]
    long_games = [s for s in all_stats if s.total_steps >= 500]
    
    if short_games:
        short_wins = sum(1 for s in short_games if s.winner == "Agent")
        print(f"  Short games (<500 steps): {len(short_games)} games, "
              f"{short_wins/len(short_games)*100:.1f}% win rate")
    
    if long_games:
        long_wins = sum(1 for s in long_games if s.winner == "Agent")
        print(f"  Long games (≥500 steps):  {len(long_games)} games, "
              f"{long_wins/len(long_games)*100:.1f}% win rate")
    
    # Aggression metric
    avg_aggression = np.mean([s.agent_attacks_declared / max(s.total_steps, 1) 
                              for s in all_stats])
    print(f"  Aggression score:         {avg_aggression*100:.2f}% (attacks per step)")
    
    # Summon efficiency
    avg_summon_rate = np.mean([s.agent_monsters_summoned / max(s.total_turns, 1) 
                                for s in all_stats])
    print(f"  Summon efficiency:        {avg_summon_rate:.2f} monsters per turn")
    
    print("=" * 80)


def main():
    """Main evaluation function."""
    if len(sys.argv) < 3:
        print("Usage: python evaluate_trained_agent.py <model_type> <model_path> [n_games] [use_real_cards]")
        print("  model_type: 'dqn' or 'ppo'")
        print("  model_path: path to trained model file")
        print("  n_games: number of games to play (default: 10)")
        print("  use_real_cards: 'true' or 'false' (default: true)")
        sys.exit(1)
    
    model_type = sys.argv[1].lower()
    model_path = sys.argv[2]
    n_games = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    use_real_cards = sys.argv[4].lower() != 'false' if len(sys.argv) > 4 else True
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)
    
    print("=" * 80)
    print(f"EVALUATING TRAINED {model_type.upper()} MODEL")
    print("=" * 80)
    print(f"Model path:       {model_path}")
    print(f"Number of games:  {n_games}")
    print(f"Using real cards: {use_real_cards}")
    print("=" * 80 + "\n")
    
    # Evaluate
    if model_type == "dqn":
        all_stats = evaluate_dqn(model_path, n_games, use_real_cards)
    elif model_type == "ppo":
        all_stats = evaluate_ppo(model_path, n_games, use_real_cards)
    else:
        print(f"Error: Unknown model type '{model_type}'. Use 'dqn' or 'ppo'.")
        sys.exit(1)
    
    # Print summary
    print_detailed_summary(all_stats, model_type)


if __name__ == "__main__":
    main()
