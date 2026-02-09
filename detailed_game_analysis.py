"""
Detailed Game Analysis - Watch trained agent play with full details.

This script loads a trained DQN model and plays games with detailed
logging of every action, board state, and decision.
"""

import torch
import numpy as np
from typing import List, Dict
from yugioh_env import YugiohEnv, decode_action
from yugioh_bot import random_bot_policy
from encode_with_embeddings import encode_state_with_ids, NUMERIC_STATE_DIM, MAX_CARD_IDS
from dqn_with_embeddings import DQNAgent_Embeddings
from environment import Phase, PositionMonster


# ============================
# BOARD STATE FORMATTING
# ============================
def format_monster(monster) -> str:
    """Format monster card for display."""
    if monster is None:
        return "[Empty]"
    
    card = monster.card
    pos = monster.position.value
    atk_def = f"ATK:{card.atk}/DEF:{card.def_}"
    
    # Simplified position display
    if monster.position == PositionMonster.FACE_UP_ATTACK:
        pos_str = "⚔️ ATK"
    elif monster.position == PositionMonster.FACE_UP_DEFENSE:
        pos_str = "🛡️ DEF"
    elif monster.position == PositionMonster.FACE_DOWN_DEFENSE:
        pos_str = "🔒 SET"
    else:
        pos_str = pos
    
    return f"{card.name} ({atk_def}) [{pos_str}]"


def format_hand(hand: List) -> str:
    """Format hand for display."""
    if not hand:
        return "  [Empty hand]"
    
    lines = []
    for i, card in enumerate(hand):
        lines.append(f"  [{i}] {card.name} (ATK:{card.atk}/DEF:{card.def_}/LV:{card.level})")
    return "\n".join(lines)


def print_board_state(env: YugiohEnv, player_idx: int = 0):
    """Print current board state in a nice format."""
    board = env.board
    agent = board.players[player_idx]
    opp = board.players[1 - player_idx]
    
    print(f"\n{'='*70}")
    print(f"TURN {board.turn} | PHASE: {board.phase.value} | Current Player: {board.current_player}")
    print(f"{'='*70}")
    
    # Opponent info
    print(f"\n👾 OPPONENT:")
    print(f"   LP: {opp.life_points}")
    print(f"   Hand: {len(opp.hand)} cards | Deck: {len(opp.deck)} cards")
    print(f"   Monster Zones:")
    for i, mz in enumerate(opp.monster_zones):
        print(f"      [{i}] {format_monster(mz)}")
    
    print(f"\n{'-'*70}")
    
    # Agent info
    print(f"\n🤖 AGENT:")
    print(f"   LP: {agent.life_points}")
    print(f"   Deck: {len(agent.deck)} cards | Normal summon used: {agent.normal_summon_used}")
    print(f"   Hand ({len(agent.hand)} cards):")
    print(format_hand(agent.hand))
    print(f"   Monster Zones:")
    for i, mz in enumerate(agent.monster_zones):
        print(f"      [{i}] {format_monster(mz)}")
    
    print(f"{'='*70}")


def format_action_detail(env: YugiohEnv, action: int) -> str:
    """Format action with detailed context."""
    action_dict = decode_action(action)
    action_type = action_dict["type"]
    agent = env.board.players[0]
    opp = env.board.players[1]
    
    if action_type == "summon_atk":
        hand_idx = action_dict["hand_idx"]
        if hand_idx < len(agent.hand):
            card = agent.hand[hand_idx]
            return f"SUMMON in ATK position: {card.name} (ATK:{card.atk}) from hand slot {hand_idx}"
        return f"SUMMON in ATK position from hand slot {hand_idx}"
    
    elif action_type == "summon_def":
        hand_idx = action_dict["hand_idx"]
        if hand_idx < len(agent.hand):
            card = agent.hand[hand_idx]
            return f"SUMMON in DEF position: {card.name} (DEF:{card.def_}) from hand slot {hand_idx}"
        return f"SUMMON in DEF position from hand slot {hand_idx}"
    
    elif action_type == "set_monster":
        hand_idx = action_dict["hand_idx"]
        if hand_idx < len(agent.hand):
            card = agent.hand[hand_idx]
            return f"SET monster: {card.name} (face-down) from hand slot {hand_idx}"
        return f"SET monster from hand slot {hand_idx}"
    
    elif action_type == "attack_direct":
        attacker_idx = action_dict["attacker_idx"]
        if attacker_idx < len(agent.monster_zones) and agent.monster_zones[attacker_idx]:
            attacker = agent.monster_zones[attacker_idx]
            return f"DIRECT ATTACK: {attacker.card.name} (ATK:{attacker.card.atk}) → Opponent LP ({opp.life_points} → {opp.life_points - attacker.card.atk})"
        return f"DIRECT ATTACK with monster {attacker_idx}"
    
    elif action_type == "attack_monster":
        attacker_idx = action_dict["attacker_idx"]
        target_idx = action_dict["target_idx"]
        details = f"ATTACK MONSTER: Zone {attacker_idx} → Zone {target_idx}"
        
        if attacker_idx < len(agent.monster_zones) and agent.monster_zones[attacker_idx]:
            attacker = agent.monster_zones[attacker_idx]
            details = f"ATTACK: {attacker.card.name} (ATK:{attacker.card.atk})"
            
            if target_idx < len(opp.monster_zones) and opp.monster_zones[target_idx]:
                target = opp.monster_zones[target_idx]
                if "FACE_UP" in target.position.value:
                    target_stat = target.card.atk if target.position == PositionMonster.FACE_UP_ATTACK else target.card.def_
                    details += f" → {target.card.name} ({target.position.value}: {target_stat})"
                else:
                    details += f" → Face-down monster"
        
        return details
    
    elif action_type == "change_position":
        monster_idx = action_dict["monster_idx"]
        if monster_idx < len(agent.monster_zones) and agent.monster_zones[monster_idx]:
            monster = agent.monster_zones[monster_idx]
            current = "ATK" if monster.position == PositionMonster.FACE_UP_ATTACK else "DEF"
            new = "DEF" if current == "ATK" else "ATK"
            return f"CHANGE POSITION: {monster.card.name} ({current} → {new})"
        return f"CHANGE POSITION: Monster {monster_idx}"
    
    elif action_type == "end_phase":
        return f"END PHASE ({env.board.phase.value})"
    
    elif action_type == "pass":
        return "PASS (no action)"
    
    else:
        return f"{action_type.upper()}"


# ============================
# GAME STATISTICS
# ============================
class GameStats:
    """Track statistics for a single game."""
    
    def __init__(self):
        self.steps = 0
        self.actions_taken = {}
        self.total_reward = 0
        self.damage_dealt = 0
        self.damage_taken = 0
        self.monsters_summoned = 0
        self.attacks_made = 0
        self.phases_ended = 0
        self.max_monsters_on_field = 0
        self.turns_survived = 0
    
    def record_action(self, action_type: str):
        """Record an action."""
        self.actions_taken[action_type] = self.actions_taken.get(action_type, 0) + 1
        
        if "summon" in action_type:
            self.monsters_summoned += 1
        elif "attack" in action_type:
            self.attacks_made += 1
        elif action_type == "end_phase":
            self.phases_ended += 1
    
    def update_field(self, num_monsters: int):
        """Update max monsters on field."""
        self.max_monsters_on_field = max(self.max_monsters_on_field, num_monsters)
    
    def print_summary(self):
        """Print game summary."""
        print(f"\n{'='*70}")
        print("GAME STATISTICS")
        print(f"{'='*70}")
        print(f"Total steps: {self.steps}")
        print(f"Total reward: {self.total_reward:.2f}")
        print(f"Turns survived: {self.turns_survived}")
        print(f"\nActions taken:")
        for action_type, count in sorted(self.actions_taken.items(), key=lambda x: -x[1]):
            print(f"  - {action_type}: {count}")
        print(f"\nCombat stats:")
        print(f"  - Monsters summoned: {self.monsters_summoned}")
        print(f"  - Attacks made: {self.attacks_made}")
        print(f"  - Max monsters on field: {self.max_monsters_on_field}")
        print(f"  - Damage dealt: {self.damage_dealt}")
        print(f"  - Damage taken: {self.damage_taken}")
        print(f"{'='*70}")


# ============================
# DETAILED GAME PLAYER
# ============================
def play_detailed_game(
    agent: DQNAgent_Embeddings,
    game_number: int,
    max_steps: int = 500,
    show_every_step: bool = True,
) -> Dict:
    """
    Play one game with detailed logging.
    
    Args:
        agent: Trained agent
        game_number: Game number for display
        max_steps: Maximum steps per game
        show_every_step: If False, only show major actions
    
    Returns:
        Dict with game results
    """
    print(f"\n\n{'#'*70}")
    print(f"GAME {game_number}")
    print(f"{'#'*70}")
    
    env = YugiohEnv(opponent_policy=random_bot_policy, use_real_cards=True, max_turns=100)
    stats = GameStats()
    
    obs, info = env.reset()
    numeric_state, card_ids = encode_state_with_ids(env.board, 0)
    done = False
    
    # Initial board state
    print_board_state(env, 0)
    
    while not done and stats.steps < max_steps:
        if env.done:
            break
        
        # Get legal actions
        legal_actions = env._get_legal_actions()
        if not legal_actions:
            break
        
        # Agent selects action
        action = agent.select_action(numeric_state, card_ids, legal_actions, epsilon=0.0)
        action_dict = decode_action(action)
        action_type = action_dict["type"]
        
        # Record action
        stats.record_action(action_type)
        
        # Show action (filter out pass/end_phase if show_every_step=False)
        if show_every_step or action_type not in ["pass", "end_phase"]:
            print(f"\n🎯 Step {stats.steps + 1} | Agent action:")
            print(f"   {format_action_detail(env, action)}")
        
        # Take step
        prev_agent_lp = env.board.players[0].life_points
        prev_opp_lp = env.board.players[1].life_points
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        stats.steps += 1
        stats.total_reward += reward
        
        # Track damage
        new_agent_lp = env.board.players[0].life_points
        new_opp_lp = env.board.players[1].life_points
        
        if new_opp_lp < prev_opp_lp:
            damage = prev_opp_lp - new_opp_lp
            stats.damage_dealt += damage
            if show_every_step or action_type == "attack_direct":
                print(f"   💥 Dealt {damage} damage! (Opp LP: {prev_opp_lp} → {new_opp_lp})")
        
        if new_agent_lp < prev_agent_lp:
            damage = prev_agent_lp - new_agent_lp
            stats.damage_taken += damage
            print(f"   ⚠️  Took {damage} damage! (Agent LP: {prev_agent_lp} → {new_agent_lp})")
        
        # Update field stats
        num_monsters = sum(1 for mz in env.board.players[0].monster_zones if mz is not None)
        stats.update_field(num_monsters)
        stats.turns_survived = env.board.turn
        
        # Show board after important actions
        if action_type in ["summon_atk", "summon_def", "set_monster", "attack_direct", "attack_monster"]:
            if show_every_step:
                print_board_state(env, 0)
        
        # Get next state
        if not done and not env.done:
            numeric_state, card_ids = encode_state_with_ids(env.board, 0)
        else:
            break
    
    # Game result
    agent_lp = env.board.players[0].life_points
    opp_lp = env.board.players[1].life_points
    won = agent_lp > opp_lp
    
    print(f"\n{'='*70}")
    print(f"GAME {game_number} RESULT: {'🏆 VICTORY' if won else '💀 DEFEAT'}")
    print(f"{'='*70}")
    print(f"Final LP: Agent {agent_lp} vs Opponent {opp_lp}")
    print(f"Margin: {agent_lp - opp_lp:+d} LP")
    
    # Print statistics
    stats.print_summary()
    
    env.close()
    
    return {
        "game_number": game_number,
        "won": won,
        "agent_lp": agent_lp,
        "opp_lp": opp_lp,
        "steps": stats.steps,
        "total_reward": stats.total_reward,
        "damage_dealt": stats.damage_dealt,
        "damage_taken": stats.damage_taken,
        "monsters_summoned": stats.monsters_summoned,
        "attacks_made": stats.attacks_made,
        "turns_survived": stats.turns_survived,
    }


# ============================
# MAIN
# ============================
def main():
    """Play detailed games with trained agent."""
    
    print("="*70)
    print("DETAILED GAME ANALYSIS")
    print("="*70)
    print("Loading trained agent...")
    
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "models/best_dqn_embeddings.pth"
    
    env = YugiohEnv(opponent_policy=random_bot_policy, use_real_cards=True)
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
    
    print(f"✅ Model loaded from: {model_path}")
    print(f"   Trained winrate: {checkpoint.get('winrate', 'N/A')}")
    print(f"   Device: {device}")
    print("="*70)
    
    # Play 5 detailed games
    num_games = 5
    results = []
    
    for i in range(num_games):
        result = play_detailed_game(
            agent=agent,
            game_number=i + 1,
            max_steps=500,
            show_every_step=True,  # Set to False for less verbose output
        )
        results.append(result)
    
    # Overall summary
    print(f"\n\n{'#'*70}")
    print("OVERALL SUMMARY")
    print(f"{'#'*70}")
    
    wins = sum(1 for r in results if r["won"])
    winrate = wins / num_games * 100
    avg_steps = np.mean([r["steps"] for r in results])
    avg_lp_diff = np.mean([r["agent_lp"] - r["opp_lp"] for r in results])
    avg_damage_dealt = np.mean([r["damage_dealt"] for r in results])
    avg_summons = np.mean([r["monsters_summoned"] for r in results])
    avg_attacks = np.mean([r["attacks_made"] for r in results])
    
    print(f"\nGames played: {num_games}")
    print(f"Wins: {wins}/{num_games} ({winrate:.1f}%)")
    print(f"Average steps: {avg_steps:.1f}")
    print(f"Average LP difference: {avg_lp_diff:+.0f}")
    print(f"Average damage dealt: {avg_damage_dealt:.0f}")
    print(f"Average monsters summoned: {avg_summons:.1f}")
    print(f"Average attacks made: {avg_attacks:.1f}")
    
    print(f"\n{'#'*70}\n")


if __name__ == "__main__":
    main()
