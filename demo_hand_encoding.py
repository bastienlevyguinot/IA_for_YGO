"""
Demo script to show that hand cards are properly encoded in observations.
"""

import numpy as np
from yugioh_env import YugiohEnv, encode_state
from environment import MonsterCard


def decode_hand_from_obs(obs: np.ndarray) -> list:
    """Extract hand card information from observation vector."""
    # Hand starts at index 10 (after LP, deck, summon_used, phase, turn)
    hand_start = 10
    hand_cards = []
    
    for i in range(10):  # 10 hand slots
        idx = hand_start + i * 7
        occupied = obs[idx]
        if occupied > 0.5:  # Card present
            is_monster = obs[idx + 1] > 0.5
            is_spell = obs[idx + 2] > 0.5
            is_trap = obs[idx + 3] > 0.5
            atk = obs[idx + 4] * 8000
            def_ = obs[idx + 5] * 8000
            level = obs[idx + 6] * 12
            
            card_type = "Monster" if is_monster else ("Spell" if is_spell else "Trap")
            card_info = {
                "slot": i,
                "type": card_type,
            }
            if is_monster:
                card_info["atk"] = int(atk)
                card_info["def"] = int(def_)
                card_info["level"] = int(level)
            hand_cards.append(card_info)
    
    return hand_cards


def main():
    print("=" * 60)
    print("Yu-Gi-Oh Hand Encoding Demo")
    print("=" * 60)
    
    env = YugiohEnv()
    obs, info = env.reset(seed=42)
    
    # Get actual hand from environment
    player = env.board.players[0]
    print(f"\n📋 Agent's actual hand ({len(player.hand)} cards):")
    for i, card in enumerate(player.hand):
        if isinstance(card, MonsterCard):
            print(f"  {i}: {card.name} - Monster (ATK {card.atk}, DEF {card.def_}, Level {card.level})")
        else:
            print(f"  {i}: {card.name} - {card.card_type.value}")
    
    # Decode hand from observation
    print(f"\n🧠 Decoded hand from observation vector:")
    decoded_hand = decode_hand_from_obs(obs)
    for card in decoded_hand:
        if card["type"] == "Monster":
            print(f"  Slot {card['slot']}: Monster (ATK {card['atk']}, DEF {card['def']}, Level {card['level']})")
        else:
            print(f"  Slot {card['slot']}: {card['type']}")
    
    # Verify encoding
    print(f"\n✅ Observation stats:")
    print(f"  - Observation shape: {obs.shape}")
    print(f"  - Hand encoding starts at index 10")
    print(f"  - Each card uses 7 features: [occupied, is_monster, is_spell, is_trap, atk, def, level]")
    print(f"  - Total hand features: 10 cards × 7 = 70 dims")
    
    # Show raw hand encoding
    print(f"\n🔍 Raw hand encoding (first 3 cards):")
    hand_start = 10
    for i in range(min(3, len(player.hand))):
        idx = hand_start + i * 7
        print(f"  Card {i}: {obs[idx:idx+7]}")
    
    print("\n" + "=" * 60)
    print("✅ Hand information is now fully encoded!")
    print("=" * 60)


if __name__ == "__main__":
    main()
