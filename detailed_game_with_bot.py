"""
Detailed Game Analysis - Including BOT actions.

This script tracks and displays both agent and bot actions with full statistics.
"""

import torch
import numpy as np
from typing import List, Dict, Tuple
from yugioh_env import YugiohEnv, decode_action
from yugioh_bot import heuristic_bot_policy
from encode_with_embeddings import encode_state_with_ids, NUMERIC_STATE_DIM, MAX_CARD_IDS
from dqn_with_embeddings import DQNAgent_Embeddings
from environment import Phase, PositionMonster


# ============================
# BOT ACTION TRACKER (Wrapper)
# ============================
class BotActionTracker:
    """Wrapper for bot policy that tracks actions."""
    
    def __init__(self, base_policy):
        self.base_policy = base_policy
        self.actions = []
        self.current_env = None
    
    def __call__(self, obs, legal_actions):
        """Track and return bot action."""
        action = self.base_policy(obs, legal_actions)
        
        # Store action info
        action_info = decode_action(action)
        self.actions.append({
            'action': action,
            'action_type': action_info['type'],
            'details': action_info,
        })
        
        return action
    
    def reset(self):
        """Reset action history."""
        self.actions = []


# Use standard YugiohEnv (no override needed)
TrackedYugiohEnv = YugiohEnv


# ============================
# FORMATTING FUNCTIONS
# ============================
def format_monster(monster) -> str:
    """Format monster card for display."""
    if monster is None:
        return "[Empty]"
    
    card = monster.card
    
    if monster.position == PositionMonster.FACE_UP_ATTACK:
        pos_str = "⚔️ ATK"
    elif monster.position == PositionMonster.FACE_UP_DEFENSE:
        pos_str = "🛡️ DEF"
    elif monster.position == PositionMonster.FACE_DOWN_DEFENSE:
        pos_str = "🔒 SET"
    else:
        pos_str = monster.position.value
    
    return f"{card.name} (ATK:{card.atk}/DEF:{card.def_}) [{pos_str}]"


def format_action_detail(env: TrackedYugiohEnv, action: int, player_idx: int) -> str:
    """Format action with context for specific player."""
    action_dict = decode_action(action)
    action_type = action_dict["type"]
    player = env.board.players[player_idx]
    opponent = env.board.players[1 - player_idx]
    
    if action_type == "summon_atk":
        hand_idx = action_dict["hand_idx"]
        if hand_idx < len(player.hand):
            card = player.hand[hand_idx]
            return f"SUMMON {card.name} (ATK:{card.atk}) in ATK mode"
        return f"SUMMON from hand slot {hand_idx} in ATK mode"
    
    elif action_type == "summon_def":
        hand_idx = action_dict["hand_idx"]
        if hand_idx < len(player.hand):
            card = player.hand[hand_idx]
            return f"SUMMON {card.name} (DEF:{card.def_}) in DEF mode"
        return f"SUMMON from hand slot {hand_idx} in DEF mode"
    
    elif action_type == "set_monster":
        hand_idx = action_dict["hand_idx"]
        if hand_idx < len(player.hand):
            card = player.hand[hand_idx]
            return f"SET monster: {card.name} (face-down)"
        return f"SET monster from hand"
    
    elif action_type == "attack_direct":
        attacker_idx = action_dict["attacker_idx"]
        if attacker_idx < len(player.monster_zones) and player.monster_zones[attacker_idx]:
            attacker = player.monster_zones[attacker_idx]
            damage = attacker.card.atk
            return f"DIRECT ATTACK with {attacker.card.name} (ATK:{damage}) → {damage} damage"
        return f"DIRECT ATTACK with monster {attacker_idx}"
    
    elif action_type == "attack_monster":
        attacker_idx = action_dict["attacker_idx"]
        target_idx = action_dict["target_idx"]
        
        if attacker_idx < len(player.monster_zones) and player.monster_zones[attacker_idx]:
            attacker = player.monster_zones[attacker_idx]
            details = f"ATTACK with {attacker.card.name} (ATK:{attacker.card.atk})"
            
            if target_idx < len(opponent.monster_zones) and opponent.monster_zones[target_idx]:
                target = opponent.monster_zones[target_idx]
                if "FACE_UP" in target.position.value:
                    target_stat = target.card.atk if target.position == PositionMonster.FACE_UP_ATTACK else target.card.def_
                    details += f" → {target.card.name} ({target_stat})"
                else:
                    details += f" → Face-down monster"
            
            return details
        return f"ATTACK: Zone {attacker_idx} → Zone {target_idx}"
    
    elif action_type == "change_position":
        monster_idx = action_dict["monster_idx"]
        if monster_idx < len(player.monster_zones) and player.monster_zones[monster_idx]:
            monster = player.monster_zones[monster_idx]
            return f"CHANGE POSITION: {monster.card.name}"
        return f"CHANGE POSITION: Monster {monster_idx}"
    
    elif action_type == "end_phase":
        return f"END PHASE"
    
    elif action_type == "pass":
        return "PASS"
    
    else:
        return f"{action_type.upper()}"


# ============================
# GAME STATISTICS
# ============================
class PlayerStats:
    """Track statistics for one player."""
    
    def __init__(self, name: str):
        self.name = name
        self.actions_taken = {}
        self.monsters_summoned = 0
        self.monsters_set = 0
        self.attacks_made = 0
        self.direct_attacks = 0
        self.monster_attacks = 0
        self.damage_dealt = 0
        self.damage_taken = 0
        self.phases_ended = 0
        self.passes = 0
    
    def record_action(self, action_type: str):
        """Record an action."""
        self.actions_taken[action_type] = self.actions_taken.get(action_type, 0) + 1
        
        if action_type == "summon_atk" or action_type == "summon_def":
            self.monsters_summoned += 1
        elif action_type == "set_monster":
            self.monsters_set += 1
        elif action_type == "attack_direct":
            self.attacks_made += 1
            self.direct_attacks += 1
        elif action_type == "attack_monster":
            self.attacks_made += 1
            self.monster_attacks += 1
        elif action_type == "end_phase":
            self.phases_ended += 1
        elif action_type == "pass":
            self.passes += 1
    
    def print_summary(self):
        """Print player summary."""
        print(f"\n{self.name} STATISTICS:")
        print(f"  Actions breakdown:")
        for action_type, count in sorted(self.actions_taken.items(), key=lambda x: -x[1]):
            print(f"    - {action_type}: {count}")
        print(f"\n  Combat stats:")
        print(f"    - Monsters summoned: {self.monsters_summoned}")
        print(f"    - Monsters set: {self.monsters_set}")
        print(f"    - Total attacks: {self.attacks_made}")
        print(f"      • Direct attacks: {self.direct_attacks}")
        print(f"      • Monster attacks: {self.monster_attacks}")
        print(f"    - Damage dealt: {self.damage_dealt}")
        print(f"    - Damage taken: {self.damage_taken}")


# ============================
# DETAILED GAME PLAYER
# ============================
def play_detailed_game_with_bot(
    agent: DQNAgent_Embeddings,
    game_number: int,
    max_steps: int = 500,
    show_bot_actions: bool = True,
) -> Dict:
    """Play one game with detailed logging of both players."""
    
    print(f"\n\n{'#'*70}")
    print(f"GAME {game_number}")
    print(f"{'#'*70}")
    
    # Create bot tracker
    bot_tracker = BotActionTracker(heuristic_bot_policy)
    
    env = TrackedYugiohEnv(opponent_policy=bot_tracker, use_real_cards=True, max_turns=100)
    
    agent_stats = PlayerStats("🤖 AGENT")
    bot_stats = PlayerStats("👾 BOT")
    
    obs, info = env.reset()
    numeric_state, card_ids = encode_state_with_ids(env.board, 0)
    done = False
    steps = 0
    total_reward = 0
    
    print(f"\n{'='*70}")
    print(f"INITIAL STATE - TURN {env.board.turn}")
    print(f"{'='*70}")
    print(f"Agent LP: {env.board.players[0].life_points}")
    print(f"Bot LP: {env.board.players[1].life_points}")
    print(f"Agent hand: {len(env.board.players[0].hand)} cards")
    print(f"Bot hand: {len(env.board.players[1].hand)} cards")
    
    turn_summary = {}
    current_turn = 1
    prev_bot_actions_count = 0  # Track number of bot actions seen
    
    while not done and steps < max_steps:
        if env.done:
            break
        
        legal_actions = env._get_legal_actions()
        if not legal_actions:
            break
        
        # Track previous state for damage calculation
        prev_agent_lp = env.board.players[0].life_points
        prev_bot_lp = env.board.players[1].life_points
        
        # Agent selects action
        action = agent.select_action(numeric_state, card_ids, legal_actions, epsilon=0.0)
        action_dict = decode_action(action)
        action_type = action_dict["type"]
        
        # Record agent action
        agent_stats.record_action(action_type)
        
        # Show important agent actions
        if action_type not in ["pass", "end_phase"]:
            print(f"\n[Turn {env.board.turn}] 🤖 AGENT: {format_action_detail(env, action, 0)}")
        
        # Track turn changes
        prev_turn = env.board.turn
        
        # Take step (this will also trigger bot actions)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
        total_reward += reward
        
        # Check for damage
        new_agent_lp = env.board.players[0].life_points
        new_bot_lp = env.board.players[1].life_points
        
        if new_bot_lp < prev_bot_lp:
            damage = prev_bot_lp - new_bot_lp
            agent_stats.damage_dealt += damage
            bot_stats.damage_taken += damage
            print(f"   💥 Agent dealt {damage} damage! (Bot LP: {prev_bot_lp} → {new_bot_lp})")
        
        if new_agent_lp < prev_agent_lp:
            damage = prev_agent_lp - new_agent_lp
            bot_stats.damage_dealt += damage
            agent_stats.damage_taken += damage
            print(f"   ⚠️  Bot dealt {damage} damage! (Agent LP: {prev_agent_lp} → {new_agent_lp})")
        
        # Display new bot actions
        if show_bot_actions and len(bot_tracker.actions) > prev_bot_actions_count:
            # Get new bot actions since last check
            for bot_action_info in bot_tracker.actions[prev_bot_actions_count:]:
                bot_action_type = bot_action_info['action_type']
                bot_stats.record_action(bot_action_type)
                
                if bot_action_type not in ["pass", "end_phase"]:
                    print(f"[Turn {env.board.turn}] 👾 BOT: {format_action_detail(env, bot_action_info['action'], 1)}")
            
            prev_bot_actions_count = len(bot_tracker.actions)
        
        # Turn summary
        if env.board.turn != current_turn:
            print(f"\n{'─'*70}")
            print(f"END OF TURN {current_turn}")
            print(f"  Agent LP: {env.board.players[0].life_points} | Monsters: {sum(1 for m in env.board.players[0].monster_zones if m)}")
            print(f"  Bot LP: {env.board.players[1].life_points} | Monsters: {sum(1 for m in env.board.players[1].monster_zones if m)}")
            print(f"{'─'*70}")
            current_turn = env.board.turn
        
        # Get next state
        if not done and not env.done:
            numeric_state, card_ids = encode_state_with_ids(env.board, 0)
        else:
            break
    
    # Game result
    agent_lp = env.board.players[0].life_points
    bot_lp = env.board.players[1].life_points
    won = agent_lp > bot_lp
    
    print(f"\n{'='*70}")
    print(f"GAME {game_number} RESULT: {'🏆 AGENT WINS' if won else '💀 BOT WINS'}")
    print(f"{'='*70}")
    print(f"Final LP: Agent {agent_lp} vs Bot {bot_lp}")
    print(f"Margin: {agent_lp - bot_lp:+d} LP")
    print(f"Total steps: {steps}")
    print(f"Total turns: {env.board.turn}")
    
    # Print statistics
    print(f"\n{'='*70}")
    print("DETAILED STATISTICS")
    print(f"{'='*70}")
    
    agent_stats.print_summary()
    bot_stats.print_summary()
    
    print(f"{'='*70}")
    
    env.close()
    
    return {
        "game_number": game_number,
        "won": won,
        "agent_lp": agent_lp,
        "bot_lp": bot_lp,
        "steps": steps,
        "turns": env.board.turn,
        "agent_stats": agent_stats,
        "bot_stats": bot_stats,
    }


# ============================
# MAIN
# ============================
def main():
    """Play detailed games with bot tracking."""
    
    print("="*70)
    print("DETAILED GAME ANALYSIS - INCLUDING BOT ACTIONS")
    print("="*70)
    print("Loading trained agent...")
    
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "models/best_dqn_embeddings.pth"
    
    bot_tracker = BotActionTracker(heuristic_bot_policy)
    env = TrackedYugiohEnv(opponent_policy=bot_tracker, use_real_cards=True)
    action_size = env.action_space.n
    env.close()
    
    agent = DQNAgent_Embeddings(
        num_cards=200,
        numeric_state_dim=NUMERIC_STATE_DIM,
        num_card_positions=MAX_CARD_IDS,
        action_size=action_size,
        device=device,
        card_embedding_dim=32,
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    agent.policy_net.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"✅ Model loaded: {model_path}")
    print(f"   Trained winrate: {checkpoint.get('winrate', 'N/A')}")
    print("="*70)
    
    # Play 5 detailed games
    num_games = 5
    results = []
    
    for i in range(num_games):
        result = play_detailed_game_with_bot(
            agent=agent,
            game_number=i + 1,
            max_steps=500,
            show_bot_actions=True,
        )
        results.append(result)
    
    # Overall summary
    print(f"\n\n{'#'*70}")
    print("OVERALL SUMMARY")
    print(f"{'#'*70}")
    
    wins = sum(1 for r in results if r["won"])
    winrate = wins / num_games * 100
    
    print(f"\nGames played: {num_games}")
    print(f"Agent wins: {wins}/{num_games} ({winrate:.1f}%)")
    print(f"Bot wins: {num_games - wins}/{num_games} ({100-winrate:.1f}%)")
    
    # Aggregate stats
    total_agent_summons = sum(r["agent_stats"].monsters_summoned for r in results)
    total_agent_attacks = sum(r["agent_stats"].attacks_made for r in results)
    total_agent_damage = sum(r["agent_stats"].damage_dealt for r in results)
    
    total_bot_summons = sum(r["bot_stats"].monsters_summoned for r in results)
    total_bot_attacks = sum(r["bot_stats"].attacks_made for r in results)
    total_bot_damage = sum(r["bot_stats"].damage_dealt for r in results)
    
    print(f"\n🤖 AGENT TOTALS:")
    print(f"  - Monsters summoned: {total_agent_summons}")
    print(f"  - Attacks made: {total_agent_attacks}")
    print(f"  - Total damage: {total_agent_damage}")
    
    print(f"\n👾 BOT TOTALS:")
    print(f"  - Monsters summoned: {total_bot_summons}")
    print(f"  - Attacks made: {total_bot_attacks}")
    print(f"  - Total damage: {total_bot_damage}")
    
    print(f"\n{'#'*70}\n")


if __name__ == "__main__":
    main()
