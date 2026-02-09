"""
State encoding with Card IDs for embedding-based DQN.

This module provides an alternative encoding where cards are represented
by their unique IDs instead of numerical stats, enabling the neural network
to learn card-specific representations (embeddings).
"""

import numpy as np
from typing import Tuple
from environment import Board, MonsterCard, Phase, PositionMonster


# Dimensions pour la nouvelle observation
# Partie numérique (sans cartes détaillées) : ~50 dims
# Card IDs : 20 positions (10 main + 5 terrain agent + 5 terrain adverse)
NUMERIC_STATE_DIM = 50
MAX_CARD_IDS = 20


def encode_state_with_ids(board: Board, player_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode board state with separate numeric features and card IDs.
    
    Args:
        board: Current board state
        player_idx: Index of the player (0 or 1)
    
    Returns:
        Tuple of:
        - numeric_state: numpy array of shape (NUMERIC_STATE_DIM,) with numerical features
        - card_ids: numpy array of shape (MAX_CARD_IDS,) with card IDs (0 = empty)
    """
    cur_player = board.players[player_idx]
    opp_player = board.players[1 - player_idx]
    
    # --- NUMERIC STATE (sans détails des cartes) ---
    numeric_state = np.zeros(NUMERIC_STATE_DIM, dtype=np.float32)
    idx = 0
    
    # Current player info (10 dims)
    numeric_state[idx] = cur_player.life_points / 8000.0
    idx += 1
    numeric_state[idx] = len(cur_player.deck) / 60.0
    idx += 1
    numeric_state[idx] = 1.0 if cur_player.normal_summon_used else 0.0
    idx += 1
    
    # Phase one-hot (6 dims)
    phase_map = {Phase.DRAW: 0, Phase.STANDBY: 1, Phase.MAIN_1: 2, 
                 Phase.BATTLE: 3, Phase.MAIN_2: 4, Phase.END: 5}
    if board.current_player == player_idx:
        numeric_state[idx + phase_map.get(board.phase, 0)] = 1.0
    idx += 6
    
    numeric_state[idx] = board.turn / 100.0
    idx += 1
    
    # Agent monster zones - stats only (5 × 4 = 20 dims)
    # [occupied, position_code, face_up, can_attack]
    for mz in cur_player.monster_zones:
        if mz is None:
            idx += 4
        else:
            numeric_state[idx] = 1.0  # occupied
            # Position encoding
            if mz.position == PositionMonster.FACE_UP_ATTACK:
                numeric_state[idx + 1] = 0.0
            elif mz.position == PositionMonster.FACE_UP_DEFENSE:
                numeric_state[idx + 1] = 0.33
            elif mz.position == PositionMonster.FACE_DOWN_DEFENSE:
                numeric_state[idx + 1] = 0.66
            numeric_state[idx + 2] = 1.0 if "FACE_UP" in mz.position.value else 0.0
            # Can attack this turn? (simplified - assume yes if face-up attack)
            numeric_state[idx + 3] = 1.0 if mz.position == PositionMonster.FACE_UP_ATTACK else 0.0
            idx += 4
    
    # Opponent info (3 dims)
    numeric_state[idx] = opp_player.life_points / 8000.0
    idx += 1
    numeric_state[idx] = len(opp_player.hand) / 10.0
    idx += 1
    numeric_state[idx] = len(opp_player.deck) / 60.0
    idx += 1
    
    # Opponent monster zones - metadata only (5 × 2 = 10 dims)
    # [occupied, face_up]
    for mz in opp_player.monster_zones:
        if mz is None:
            idx += 2
        else:
            numeric_state[idx] = 1.0  # occupied
            numeric_state[idx + 1] = 1.0 if "FACE_UP" in mz.position.value else 0.0
            idx += 2
    
    # --- CARD IDS ---
    card_ids = np.zeros(MAX_CARD_IDS, dtype=np.int64)
    card_idx = 0
    
    # Agent hand (10 slots)
    for i in range(10):
        if i < len(cur_player.hand):
            card = cur_player.hand[i]
            if isinstance(card, MonsterCard):
                card_ids[card_idx] = card.cid
        card_idx += 1
    
    # Agent monster zones (5 slots)
    for mz in cur_player.monster_zones:
        if mz is not None:
            card_ids[card_idx] = mz.card.cid
        card_idx += 1
    
    # Opponent monster zones (5 slots) - only if face-up
    for mz in opp_player.monster_zones:
        if mz is not None and "FACE_UP" in mz.position.value:
            card_ids[card_idx] = mz.card.cid
        # If face-down, leave as 0 (unknown)
        card_idx += 1
    
    return numeric_state, card_ids


def get_card_stats_from_id(card_id: int) -> dict:
    """
    Helper function to get card stats from ID.
    This would typically query a card database.
    
    For now, returns dummy stats since we're using embeddings.
    """
    # This is for debugging/visualization only
    # The neural network will learn these relationships via embeddings
    return {
        "cid": card_id,
        "name": f"Card_{card_id}",
        # Stats will be learned by the embedding layer
    }


def decode_card_ids(card_ids: np.ndarray, card_database: dict = None) -> list:
    """
    Decode card IDs to human-readable format.
    
    Args:
        card_ids: Array of card IDs
        card_database: Optional dict mapping cid -> card info
    
    Returns:
        List of card info dicts
    """
    cards = []
    for cid in card_ids:
        if cid == 0:
            cards.append({"name": "Empty", "cid": 0})
        elif card_database and cid in card_database:
            cards.append(card_database[cid])
        else:
            cards.append({"name": f"Card_{cid}", "cid": int(cid)})
    return cards


if __name__ == "__main__":
    # Test the encoding
    from yugioh_env import YugiohEnv
    
    print("Testing new encoding with card IDs...")
    env = YugiohEnv(use_real_cards=True)
    obs_old, info = env.reset(seed=42)
    
    # New encoding
    numeric_state, card_ids = encode_state_with_ids(env.board, 0)
    
    print(f"\n✅ Old encoding: {obs_old.shape} = {len(obs_old)} dims")
    print(f"✅ New encoding:")
    print(f"   - Numeric state: {numeric_state.shape} = {len(numeric_state)} dims")
    print(f"   - Card IDs: {card_ids.shape} = {len(card_ids)} IDs")
    print(f"   - Total params: {len(numeric_state)} + embeddings")
    
    print(f"\n📊 Compression:")
    print(f"   - Old: {len(obs_old)} dims with card stats")
    print(f"   - New: {len(numeric_state)} numeric + {len(card_ids)} IDs")
    print(f"   - Embeddings will expand to: {len(numeric_state)} + {len(card_ids)} × 32 = {len(numeric_state) + len(card_ids) * 32} dims")
    
    print(f"\n🎴 Card IDs in hand (first 10):")
    cards = decode_card_ids(card_ids[:10])
    for i, card in enumerate(cards):
        if card["cid"] > 0:
            print(f"   Slot {i}: {card['name']} (ID: {card['cid']})")
    
    print(f"\n⚔️  Card IDs on field (next 5):")
    field_cards = decode_card_ids(card_ids[10:15])
    for i, card in enumerate(field_cards):
        if card["cid"] > 0:
            print(f"   Zone {i}: {card['name']} (ID: {card['cid']})")
    
    print(f"\n🎯 Key advantages:")
    print("   ✅ Each card has unique representation")
    print("   ✅ Network learns card similarities automatically")
    print("   ✅ Easy to add card effects later")
    print("   ✅ Scales to 100+ cards without dimension explosion")
    
    env.close()
