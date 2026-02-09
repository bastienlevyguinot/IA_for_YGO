"""
Demo script showing the difference between Normal Summon and Special Summon.
"""

from collections import deque
from environment import (
    Player,
    MonsterCard,
    CardType,
    Position,
    MonsterAttribute,
    MonsterType,
    Zone,
)


def create_test_monster(cid: int, name: str, atk: int, def_: int, level: int) -> MonsterCard:
    """Helper to create a test monster."""
    return MonsterCard(
        cid=cid,
        name=name,
        card_type=CardType.MONSTER,
        Location=Zone.HAND,
        atk=atk,
        def_=def_,
        level=level,
        type_=MonsterType.WARRIOR,
        attribute=MonsterAttribute.LIGHT,
        position=Position.FACE_UP_ATTACK,
    )


def main():
    print("=" * 60)
    print("Normal Summon vs Special Summon Demo")
    print("=" * 60)

    # Create player with test monsters
    player = Player(
        name="TestPlayer",
        life_points=8000,
        deck=deque(),
    )

    # Add monsters to hand and graveyard
    monster1 = create_test_monster(1, "Dark Magician", 2500, 2100, 7)
    monster2 = create_test_monster(2, "Blue-Eyes", 3000, 2500, 8)
    monster3 = create_test_monster(3, "Kuriboh", 300, 200, 1)
    monster4 = create_test_monster(4, "Celtic Guardian", 1400, 1200, 4)
    
    player.hand.append(monster1)
    player.hand.append(monster2)
    player.hand.append(monster3)
    player.graveyard.append(monster4)

    print(f"\n📋 Initial state:")
    print(f"  Hand: {[c.name for c in player.hand]}")
    print(f"  Graveyard: {[c.name for c in player.graveyard]}")
    print(f"  Normal summon used: {player.normal_summon_used}")
    print(f"  Monster zones: {[None if m is None else m.card.name for m in player.monster_zones]}")

    # ==========================================
    # Test 1: Normal Summon (LIMITED)
    # ==========================================
    print(f"\n{'='*60}")
    print("Test 1: Normal Summon (1 per turn limit)")
    print("=" * 60)

    print(f"\n✅ Normal Summon Dark Magician (hand[0])...")
    zone_idx = player.normal_summon_from_hand(0, Position.FACE_UP_ATTACK)
    print(f"  → Summoned to zone {zone_idx}")
    print(f"  → Normal summon used: {player.normal_summon_used}")
    print(f"  → Monster zones: {[None if m is None else m.card.name for m in player.monster_zones]}")

    print(f"\n❌ Try to Normal Summon again (should FAIL)...")
    try:
        player.normal_summon_from_hand(0, Position.FACE_UP_ATTACK)
        print("  → ERROR: Should have failed!")
    except ValueError as e:
        print(f"  → Correctly blocked: {e}")

    # ==========================================
    # Test 2: Special Summon (UNLIMITED)
    # ==========================================
    print(f"\n{'='*60}")
    print("Test 2: Special Summon (unlimited per turn)")
    print("=" * 60)

    print(f"\n✅ Special Summon Blue-Eyes from hand[0]...")
    zone_idx = player.special_summon_from_hand(0, Position.FACE_UP_ATTACK)
    print(f"  → Summoned to zone {zone_idx}")
    print(f"  → Normal summon used: {player.normal_summon_used} (still True from earlier)")
    print(f"  → Monster zones: {[None if m is None else m.card.name for m in player.monster_zones]}")

    print(f"\n✅ Special Summon Kuriboh from hand[0] (again!)...")
    zone_idx = player.special_summon_from_hand(0, Position.FACE_UP_DEFENSE)
    print(f"  → Summoned to zone {zone_idx}")
    print(f"  → Monster zones: {[None if m is None else m.card.name for m in player.monster_zones]}")

    print(f"\n✅ Special Summon Celtic Guardian from graveyard...")
    zone_idx = player.special_summon_from_graveyard(0, Position.FACE_UP_ATTACK)
    print(f"  → Summoned to zone {zone_idx}")
    print(f"  → Graveyard now: {[c.name for c in player.graveyard]}")
    print(f"  → Monster zones: {[None if m is None else m.card.name for m in player.monster_zones]}")

    # ==========================================
    # Summary
    # ==========================================
    print(f"\n{'='*60}")
    print("📊 Summary")
    print("=" * 60)
    print(f"\n✅ Key differences:")
    print(f"  1. Normal Summon: LIMITED to 1 per turn")
    print(f"     - Sets normal_summon_used = True")
    print(f"     - Blocked if already used")
    print(f"\n  2. Special Summon: UNLIMITED per turn")
    print(f"     - Does NOT set normal_summon_used")
    print(f"     - Can be used multiple times")
    print(f"     - Can summon from hand, graveyard, or deck")
    print(f"\n  3. In this demo we did:")
    print(f"     - 1x Normal Summon (Dark Magician)")
    print(f"     - 3x Special Summons (Blue-Eyes, Kuriboh, Celtic Guardian)")
    print(f"     - Total: 4 monsters on field in one turn!")

    print(f"\n{'='*60}")
    print("✅ Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
