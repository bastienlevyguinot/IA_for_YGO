"""
Yu-Gi-Oh! Gym Environment for RL training.

This is a simplified but extensible Yu-Gi-Oh environment focusing on:
- Basic summons, sets, attacks
- Action masking (critical for card games)
- Minimal subset of rules (no chains, no complex effects initially)
- Bot opponent for training

Compatible with gymnasium API.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque
import random

try:
    import gymnasium as gym
    from gymnasium import spaces
except ModuleNotFoundError:
    import gym
    from gym import spaces

from environment import (
    Board,
    Player,
    MonsterCard,
    # SpellCard,  # COMMENTED OUT - MONSTERS ONLY
    # TrapCard,  # COMMENTED OUT - MONSTERS ONLY
    Card,
    CardType,
    Phase,
    PositionMonster,
    Zone,
    MonsterAttribute,
    MonsterType,
)


# -----------------------------
# Action space definition
# -----------------------------
# We define a fixed action space of K actions, indexed 0..K-1
# Action categories:
#   0-9: Meta actions (end phase, pass, etc.)
#   10-19: Summon hand[i] in attack (i=0..9, but hand max 6, rest unused)
#   20-29: Summon hand[i] in defense
#   30-39: Set monster hand[i]
#   40-49: Set spell/trap hand[i] (COMMENTED OUT - MONSTERS ONLY)
#   50-54: Change position monster zone[i]
#   55-79: Attack with monster[i] -> target[j] (5x5 = 25 combos)
#   80-84: Attack directly with monster[i]
# Total: 85 actions (simple starter set)

ACTION_END_PHASE = 0
ACTION_PASS = 1

ACTION_SUMMON_ATK_START = 10
ACTION_SUMMON_DEF_START = 20
ACTION_SET_MONSTER_START = 30
ACTION_SET_SPELL_TRAP_START = 40
ACTION_CHANGE_POS_START = 50
ACTION_ATTACK_MONSTER_START = 55  # attack[i] -> target[j], encoded as 55 + i*5 + j
ACTION_ATTACK_DIRECT_START = 80

NUM_ACTIONS = 85


def decode_action(action: int) -> Dict:
    """Decode an action index into a human-readable dict."""
    if action == ACTION_END_PHASE:
        return {"type": "end_phase"}
    if action == ACTION_PASS:
        return {"type": "pass"}

    if ACTION_SUMMON_ATK_START <= action < ACTION_SUMMON_ATK_START + 10:
        return {"type": "summon_atk", "hand_idx": action - ACTION_SUMMON_ATK_START}
    if ACTION_SUMMON_DEF_START <= action < ACTION_SUMMON_DEF_START + 10:
        return {"type": "summon_def", "hand_idx": action - ACTION_SUMMON_DEF_START}
    if ACTION_SET_MONSTER_START <= action < ACTION_SET_MONSTER_START + 10:
        return {"type": "set_monster", "hand_idx": action - ACTION_SET_MONSTER_START}
    # ====== SPELL/TRAP ACTIONS (COMMENTED OUT - MONSTERS ONLY) ======
    # if ACTION_SET_SPELL_TRAP_START <= action < ACTION_SET_SPELL_TRAP_START + 10:
    #     return {"type": "set_spell_trap", "hand_idx": action - ACTION_SET_SPELL_TRAP_START}
    # ================================================================
    if ACTION_CHANGE_POS_START <= action < ACTION_CHANGE_POS_START + 5:
        return {"type": "change_pos", "zone_idx": action - ACTION_CHANGE_POS_START}

    if ACTION_ATTACK_MONSTER_START <= action < ACTION_ATTACK_MONSTER_START + 25:
        offset = action - ACTION_ATTACK_MONSTER_START
        attacker = offset // 5
        target = offset % 5
        return {"type": "attack_monster", "attacker_idx": attacker, "target_idx": target}

    if ACTION_ATTACK_DIRECT_START <= action < ACTION_ATTACK_DIRECT_START + 5:
        return {"type": "attack_direct", "attacker_idx": action - ACTION_ATTACK_DIRECT_START}

    return {"type": "unknown", "action": action}


# -----------------------------
# Observation encoding
# -----------------------------
# State features (detailed):
# Current player:
#   - LP (1)
#   - Deck size (1)
#   - Normal summon used (1)
#   - Phase (6 one-hot)
#   - Turn number (1)
#   - Hand cards (10 x 7 = 70): [occupied, is_monster, is_spell, is_trap, atk/8000, def/8000, level/12]
#   - Monster zones (5 x 6 = 30): [occupied, atk/8000, def/8000, level/12, position_code, face_up]
#   - Spell/trap zones (5 x 2 = 10): [occupied, face_up]
# Opponent (hand cards hidden):
#   - LP (1)
#   - Hand size (1)
#   - Deck size (1)
#   - Monster zones (5 x 6 = 30)
#   - Spell/trap zones (5 x 2 = 10)
# Total: 10 + 70 + 30 + 10 + 3 + 30 + 10 = 163 dims


OBS_DIM = 170  # With margin for future additions


def encode_state(board: Board, player_idx: int) -> np.ndarray:
    """Encode the board state from the perspective of player_idx."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    idx = 0

    cur_player = board.players[player_idx]
    opp_player = board.players[1 - player_idx]

    # --- Current player ---
    obs[idx] = cur_player.life_points / 8000.0
    idx += 1
    obs[idx] = len(cur_player.deck) / 60.0  # normalize by typical deck size
    idx += 1
    obs[idx] = 1.0 if cur_player.normal_summon_used else 0.0
    idx += 1

    # Phase one-hot (6)
    phase_map = {Phase.DRAW: 0, Phase.STANDBY: 1, Phase.MAIN_1: 2, Phase.BATTLE: 3, Phase.MAIN_2: 4, Phase.END: 5}
    if board.current_player == player_idx:
        obs[idx + phase_map.get(board.phase, 0)] = 1.0
    idx += 6

    obs[idx] = board.turn / 100.0  # normalize turn number
    idx += 1

    # Hand cards (10 slots x 7 features = 70)
    # Features: [occupied, is_monster, is_spell (UNUSED), is_trap (UNUSED), atk/8000, def/8000, level/12]
    # MONSTERS ONLY: is_spell and is_trap are always 0
    for i in range(10):  # Max 10 hand slots
        if i < len(cur_player.hand):
            card = cur_player.hand[i]
            obs[idx] = 1.0  # occupied
            obs[idx + 1] = 1.0 if isinstance(card, MonsterCard) else 0.0
            # obs[idx + 2] = 1.0 if isinstance(card, SpellCard) else 0.0  # COMMENTED OUT - MONSTERS ONLY
            # obs[idx + 3] = 1.0 if isinstance(card, TrapCard) else 0.0  # COMMENTED OUT - MONSTERS ONLY
            obs[idx + 2] = 0.0  # Always 0 (no spells)
            obs[idx + 3] = 0.0  # Always 0 (no traps)
            if isinstance(card, MonsterCard):
                obs[idx + 4] = card.atk / 8000.0
                obs[idx + 5] = card.def_ / 8000.0
                obs[idx + 6] = card.level / 12.0
            # else: all features remain 0 (empty slot - but we only have monsters now)
        # else: all features remain 0 (empty slot)
        idx += 7

    # Monster zones (5 x 6 = 30)
    for mz in cur_player.monster_zones:
        if mz is None:
            idx += 6
        else:
            obs[idx] = 1.0  # occupied
            obs[idx + 1] = mz.card.atk / 8000.0
            obs[idx + 2] = mz.card.def_ / 8000.0
            obs[idx + 3] = mz.card.level / 12.0
            # Position encoding: 0=atk, 1=def_face_up, 2=def_face_down
            if mz.position == PositionMonster.FACE_UP_ATTACK:
                obs[idx + 4] = 0.0
            elif mz.position == PositionMonster.FACE_UP_DEFENSE:
                obs[idx + 4] = 0.33
            elif mz.position == PositionMonster.FACE_DOWN_DEFENSE:
                obs[idx + 4] = 0.66
            obs[idx + 5] = 1.0 if "FACE_UP" in mz.position.value else 0.0
            idx += 6

    # ====== SPELL/TRAP ZONES (COMMENTED OUT - MONSTERS ONLY) ======
    # Spell/trap zones (5 x 2 = 10) - keep space but fill with 0
    # for st in cur_player.spell_trap_zones:
    #     if st is None:
    #         idx += 2
    #     else:
    #         obs[idx] = 1.0  # occupied
    #         obs[idx + 1] = 1.0 if st.position != Position.SET else 0.0
    #         idx += 2
    # Just skip the 10 dims (already 0)
    idx += 10
    # ================================================================

    # --- Opponent (public info) ---
    obs[idx] = opp_player.life_points / 8000.0
    idx += 1
    obs[idx] = len(opp_player.hand) / 10.0
    idx += 1
    obs[idx] = len(opp_player.deck) / 60.0
    idx += 1

    # Opponent monster zones (5 x 6 = 30)
    for mz in opp_player.monster_zones:
        if mz is None:
            idx += 6
        else:
            obs[idx] = 1.0
            # Only visible if face-up
            if "FACE_UP" in mz.position.value:
                obs[idx + 1] = mz.card.atk / 8000.0
                obs[idx + 2] = mz.card.def_ / 8000.0
                obs[idx + 3] = mz.card.level / 12.0
                if mz.position == PositionMonster.FACE_UP_ATTACK:
                    obs[idx + 4] = 0.0
                else:
                    obs[idx + 4] = 0.33
                obs[idx + 5] = 1.0
            else:
                # Face-down: only know it's there + position
                obs[idx + 4] = 0.66
                obs[idx + 5] = 0.0
            idx += 6

    # ====== OPPONENT SPELL/TRAP ZONES (COMMENTED OUT - MONSTERS ONLY) ======
    # Opponent spell/trap zones (5 x 2 = 10) - keep space but fill with 0
    # for st in opp_player.spell_trap_zones:
    #     if st is None:
    #         idx += 2
    #     else:
    #         obs[idx] = 1.0
    #         obs[idx + 1] = 1.0 if st.position != Position.SET else 0.0
    #         idx += 2
    # Just skip the 10 dims (already 0)
    idx += 10
    # ================================================================

    return obs


# -----------------------------
# YugiohEnv
# -----------------------------


class YugiohEnv(gym.Env):
    """Yu-Gi-Oh! Gym environment with action masking."""

    metadata = {"render_modes": []}

    def __init__(self, opponent_policy=None, max_turns: int = 100, use_real_cards: bool = False):
        super().__init__()
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        self.opponent_policy = opponent_policy  # callable(obs, legal_actions) -> action
        self.max_turns = max_turns
        self.use_real_cards = use_real_cards  # Use real cards from ygo_cards.py

        self.board: Optional[Board] = None
        self.agent_player_idx = 0  # agent is always player 0
        self.done = False
        self.info: Dict = {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Create 2 players with simple decks (for testing: just normal monsters)
        deck1 = self._create_simple_deck(seed_offset=0)
        deck2 = self._create_simple_deck(seed_offset=100)

        p1 = Player(name="Agent", life_points=8000, deck=deque(deck1))
        p2 = Player(name="Opponent", life_points=8000, deck=deque(deck2))
        p1.shuffle_deck()
        p2.shuffle_deck()

        # Draw starting hands (5 cards each)
        p1.draw(5)
        p2.draw(5)

        self.board = Board(players=(p1, p2), turn=1, current_player=0, first_turn_of_duel=True)
        self.done = False
        self.info = {"legal_actions": self._get_legal_actions()}
        
        # Initialize LP tracking for reward shaping
        self._prev_agent_lp = 8000
        self._prev_opp_lp = 8000

        obs = encode_state(self.board, self.agent_player_idx)
        return obs, self.info

    def step(self, action: int):
        if self.done:
            raise RuntimeError("Episode is done. Call reset().")

        # Check if it's agent's turn
        if self.board.current_player != self.agent_player_idx:
            raise RuntimeError("Not agent's turn.")

        legal = self._get_legal_actions()
        if action not in legal:
            # Illegal action: penalize heavily and end episode
            reward = -10.0
            self.done = True
            obs = encode_state(self.board, self.agent_player_idx)
            self.info = {"legal_actions": [], "reason": "illegal_action"}
            return obs, reward, True, False, self.info

        # Apply action
        self._apply_action(action)

        # Check win condition
        winner = self.board.check_win_condition()
        if winner is not None:
            self.done = True
            reward = 1.0 if winner == self.agent_player_idx else -1.0
            obs = encode_state(self.board, self.agent_player_idx)
            self.info = {"legal_actions": [], "winner": winner}
            return obs, reward, True, False, self.info

        # Check max turns
        if self.board.turn > self.max_turns:
            self.done = True
            obs = encode_state(self.board, self.agent_player_idx)
            self.info = {"legal_actions": [], "reason": "max_turns"}
            return obs, 0.0, False, True, self.info

        # If opponent's turn, let opponent play until back to agent
        while self.board.current_player != self.agent_player_idx and not self.done:
            self._opponent_turn()
            winner = self.board.check_win_condition()
            if winner is not None:
                self.done = True
                reward = 1.0 if winner == self.agent_player_idx else -1.0
                obs = encode_state(self.board, self.agent_player_idx)
                self.info = {"legal_actions": [], "winner": winner}
                return obs, reward, True, False, self.info
            if self.board.turn > self.max_turns:
                self.done = True
                obs = encode_state(self.board, self.agent_player_idx)
                self.info = {"legal_actions": [], "reason": "max_turns"}
                return obs, 0.0, False, True, self.info

        # Enhanced reward shaping
        reward = 0.0
        
        # 1. LP difference (main reward signal)
        agent_lp = self.board.players[self.agent_player_idx].life_points
        opp_lp = self.board.players[1 - self.agent_player_idx].life_points
        lp_diff = agent_lp - opp_lp
        reward += lp_diff / 8000.0  # Normalized LP advantage (-1.0 to +1.0)
        
        # 2. Reward for damaging opponent
        if hasattr(self, '_prev_opp_lp'):
            damage_dealt = self._prev_opp_lp - opp_lp
            if damage_dealt > 0:
                reward += damage_dealt / 4000.0  # Bonus for dealing damage
        self._prev_opp_lp = opp_lp
        
        # 3. Penalty for taking damage
        if hasattr(self, '_prev_agent_lp'):
            damage_taken = self._prev_agent_lp - agent_lp
            if damage_taken > 0:
                reward -= damage_taken / 4000.0  # Penalty for taking damage
        self._prev_agent_lp = agent_lp
        
        # 4. Small reward for board presence (monsters on field)
        agent_monsters = sum(1 for mz in self.board.players[self.agent_player_idx].monster_zones if mz is not None)
        opp_monsters = sum(1 for mz in self.board.players[1 - self.agent_player_idx].monster_zones if mz is not None)
        reward += (agent_monsters - opp_monsters) * 0.01
        
        # 5. Reward for attacking (encourages aggression)
        from yugioh_env import decode_action
        action_dict = decode_action(action)
        if "attack" in action_dict.get("type", ""):
            reward += 0.01  # Small reward for attacking
        
        # 6. Penalty for passing when strategic actions are available
        # Discourage excessive passivity
        legal_actions = self._get_legal_actions()
        strategic_actions = [a for a in legal_actions 
                            if decode_action(a).get("type") not in ["pass", "end_phase"]]
        
        if action_dict.get("type") == "pass" and len(strategic_actions) > 0:
            reward -= 0.002  # Small penalty for passing when you could do something

        obs = encode_state(self.board, self.agent_player_idx)
        self.info = {"legal_actions": legal_actions}
        return obs, reward, False, False, self.info

    def _opponent_turn(self):
        """Let opponent play until they pass turn."""
        if self.opponent_policy is None:
            # Simple random bot
            from yugioh_bot import random_bot_policy
            policy = random_bot_policy
        else:
            policy = self.opponent_policy

        # Opponent plays actions until end of turn
        while self.board.current_player != self.agent_player_idx:
            legal = self._get_legal_actions()
            if not legal or ACTION_END_PHASE in legal:
                # End phase to advance turn
                self._apply_action(ACTION_END_PHASE)
                if self.board.phase == Phase.DRAW:
                    break  # turn switched
            else:
                obs = encode_state(self.board, self.board.current_player)
                action = policy(obs, legal)
                self._apply_action(action)

    def _get_legal_actions(self) -> List[int]:
        """Return list of legal action indices at current state."""
        legal = []
        cur_player = self.board.cur()
        phase = self.board.phase

        # Always can end phase (or pass)
        legal.append(ACTION_END_PHASE)
        legal.append(ACTION_PASS)

        if phase == Phase.MAIN_1 or phase == Phase.MAIN_2:
            # Summon/set actions
            if not cur_player.normal_summon_used:
                for i, card in enumerate(cur_player.hand[:10]):  # max 10 hand slots in action space
                    if isinstance(card, MonsterCard):
                        # Can summon in attack or defense, or set
                        # Level 5+ requires tribute (simplified: skip for now)
                        if card.level <= 4:
                            legal.append(ACTION_SUMMON_ATK_START + i)
                            legal.append(ACTION_SUMMON_DEF_START + i)
                            legal.append(ACTION_SET_MONSTER_START + i)

            # ====== SET SPELL/TRAP (COMMENTED OUT - MONSTERS ONLY) ======
            # Set spell/trap
            # for i, card in enumerate(cur_player.hand[:10]):
            #     if isinstance(card, (SpellCard, TrapCard)):
            #         if any(slot is None for slot in cur_player.spell_trap_zones):
            #             legal.append(ACTION_SET_SPELL_TRAP_START + i)
            # ================================================================

            # Change position (simplified: any face-up monster can change)
            for i, mz in enumerate(cur_player.monster_zones):
                if mz is not None and "FACE_UP" in mz.position.value:
                    legal.append(ACTION_CHANGE_POS_START + i)

        if phase == Phase.BATTLE:
            # Attack actions
            # First turn of duel: no battle
            if not self.board.first_turn_of_duel or self.board.turn > 1:
                for i, mz in enumerate(cur_player.monster_zones):
                    if mz is not None and mz.position == PositionMonster.FACE_UP_ATTACK:
                        # Check if monster has already attacked this turn
                        if not mz.has_attacked:
                            # Can attack directly if no opponent monsters
                            opp_has_monsters = any(m is not None for m in self.board.opp().monster_zones)
                            if not opp_has_monsters:
                                legal.append(ACTION_ATTACK_DIRECT_START + i)
                            else:
                                # Can attack each opponent monster
                                for j, opp_mz in enumerate(self.board.opp().monster_zones):
                                    if opp_mz is not None:
                                        legal.append(ACTION_ATTACK_MONSTER_START + i * 5 + j)

        return legal

    def _apply_action(self, action: int):
        """Apply an action to the board state."""
        decoded = decode_action(action)
        action_type = decoded["type"]

        if action_type == "end_phase":
            self.board.next_phase()
            # Draw phase: draw 1 card (except first turn of player 1)
            if self.board.phase == Phase.DRAW:
                if not (self.board.first_turn_of_duel and self.board.current_player == 0):
                    if len(self.board.cur().deck) > 0:
                        self.board.cur().draw(1)
                    else:
                        # Deck out
                        self.done = True
            return

        if action_type == "pass":
            return  # no-op

        if action_type == "summon_atk":
            hand_idx = decoded["hand_idx"]
            if hand_idx < len(self.board.cur().hand):
                try:
                    self.board.cur().normal_summon_from_hand(hand_idx, PositionMonster.FACE_UP_ATTACK)
                except Exception:
                    pass  # ignore errors (shouldn't happen if legal check is correct)

        if action_type == "summon_def":
            hand_idx = decoded["hand_idx"]
            if hand_idx < len(self.board.cur().hand):
                try:
                    self.board.cur().normal_summon_from_hand(hand_idx, PositionMonster.FACE_UP_DEFENSE)
                except Exception:
                    pass

        if action_type == "set_monster":
            hand_idx = decoded["hand_idx"]
            if hand_idx < len(self.board.cur().hand):
                try:
                    card = self.board.cur().hand[hand_idx]
                    if isinstance(card, MonsterCard):
                        # Set = place face-down defense (we use summon but change position)
                        # Simplified: just mark as face-down
                        z = self.board.cur()._first_empty_monster_zone()
                        if z is not None:
                            self.board.cur().hand.pop(hand_idx)
                            from environment import MonsterOnField
                            self.board.cur().monster_zones[z] = MonsterOnField(card=card, position=PositionMonster.FACE_DOWN_DEFENSE)
                            self.board.cur().normal_summon_used = True
                except Exception:
                    pass

        # ====== SET SPELL/TRAP ACTION (COMMENTED OUT - MONSTERS ONLY) ======
        # if action_type == "set_spell_trap":
        #     hand_idx = decoded["hand_idx"]
        #     if hand_idx < len(self.board.cur().hand):
        #         try:
        #             self.board.cur().set_spell_trap_from_hand(hand_idx)
        #         except Exception:
        #             pass
        # ================================================================

        if action_type == "change_pos":
            zone_idx = decoded["zone_idx"]
            mz = self.board.cur().monster_zones[zone_idx]
            if mz is not None:
                if mz.position == PositionMonster.FACE_UP_ATTACK:
                    mz.position = PositionMonster.FACE_UP_DEFENSE
                elif mz.position == PositionMonster.FACE_UP_DEFENSE:
                    mz.position = PositionMonster.FACE_UP_ATTACK

        if action_type == "attack_monster":
            attacker_idx = decoded["attacker_idx"]
            target_idx = decoded["target_idx"]
            try:
                self.board.conduct_battle(attacker_idx, target_idx)
            except Exception:
                pass

        if action_type == "attack_direct":
            attacker_idx = decoded["attacker_idx"]
            try:
                self.board.conduct_battle(attacker_idx, None)
            except Exception:
                pass

    def _create_simple_deck(self, seed_offset=0) -> List[Card]:
        """
        Create a deck of monsters.
        
        If use_real_cards is True, uses real Yu-Gi-Oh! cards from ygo_cards.py.
        Otherwise, generates simple test monsters.
        """
        if self.use_real_cards:
            # Import here to avoid circular dependency
            from ygo_cards import create_low_level_deck
            return create_low_level_deck()  # Low-level deck for easy summoning
        
        # Generate simple test deck (original implementation)
        deck = []
        for i in range(40):
            cid = seed_offset + i
            # Mix of levels 3-4 normal monsters with varying ATK/DEF
            level = 3 if i % 2 == 0 else 4
            atk = 1000 + (i * 100) % 2000
            defe = 500 + (i * 150) % 2000
            attr = [MonsterAttribute.DARK, MonsterAttribute.LIGHT, MonsterAttribute.EARTH][i % 3]
            race = [MonsterType.WARRIOR, MonsterType.SPELLCASTER, MonsterType.DRAGON][i % 3]
            card = MonsterCard(
                cid=cid,
                name=f"Monster{cid}",
                card_type=CardType.MONSTER,
                Location=Zone.DECK,
                atk=atk,
                def_=defe,
                level=level,
                type_=race,
                attribute=attr,
                position=PositionMonster.FACE_UP_ATTACK,
            )
            deck.append(card)
        return deck


if __name__ == "__main__":
    # Quick test
    env = YugiohEnv()
    obs, info = env.reset(seed=42)
    print(f"Initial obs shape: {obs.shape}")
    print(f"Legal actions: {len(info['legal_actions'])}")

    done = False
    steps = 0
    while not done and steps < 1000:
        legal = info["legal_actions"]
        if not legal:
            break
        action = random.choice(legal)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
        if steps % 10 == 0:
            print(f"Step {steps}, reward: {reward:.3f}, legal actions: {len(info.get('legal_actions', []))}")

    print(f"Episode finished in {steps} steps. Terminated: {terminated}, Truncated: {truncated}")
    if "winner" in info:
        print(f"Winner: Player {info['winner']}")
