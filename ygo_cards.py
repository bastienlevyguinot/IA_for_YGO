"""
Yu-Gi-Oh! Card Database

This module contains real Yu-Gi-Oh! cards in a format compatible with the environment.
Cards are defined as dataclass templates that can be instantiated with unique IDs.
"""

from dataclasses import dataclass
from typing import List
import random
from environment import (
    CardType,
    Zone,
    MonsterCard,
    MonsterAttribute,
    MonsterType,
    PositionMonster,
)


# ============================================================================
# MONSTER CARD TEMPLATES
# ============================================================================

@dataclass
class CardTemplate:
    """Template for creating cards with unique IDs."""
    name: str
    atk: int
    def_: int
    level: int
    attribute: MonsterAttribute
    type_: MonsterType
    
    def create_instance(self, cid: int, location: Zone = Zone.DECK) -> MonsterCard:
        """Create a MonsterCard instance from this template."""
        return MonsterCard(
            cid=cid,
            name=self.name,
            card_type=CardType.MONSTER,
            Location=location,
            atk=self.atk,
            def_=self.def_,
            level=self.level,
            type_=self.type_,
            attribute=self.attribute,
            position=PositionMonster.FACE_UP_ATTACK,
        )


# ============================================================================
# CARD DEFINITIONS (Normal Monsters - No Effects)
# ============================================================================

DRAGON_BLANC_AUX_YEUX_BLEUS = CardTemplate(
    name="Dragon Blanc aux Yeux Bleus",
    atk=3000,
    def_=2500,
    level=8,
    attribute=MonsterAttribute.LIGHT,
    type_=MonsterType.DRAGON,
)

ELECTRO_DRAGONQUEUE = CardTemplate(
    name="Electro-Dragonqueue",
    atk=2500,
    def_=1000,
    level=6,
    attribute=MonsterAttribute.LIGHT,
    type_=MonsterType.DRAGON,
)

CRANE_INVOQUE = CardTemplate(
    name="Crane Invoqué",
    atk=2500,
    def_=1200,
    level=6,
    attribute=MonsterAttribute.DARK,
    type_=MonsterType.FIEND,
)

BATTLE_OX = CardTemplate(
    name="Battle Ox",
    atk=1700,
    def_=1000,
    level=4,
    attribute=MonsterAttribute.EARTH,
    type_=MonsterType.BEAST_WARRIOR,
)

AIX_RAIDER = CardTemplate(
    name="Aix Raider",
    atk=1700,
    def_=1150,
    level=4,
    attribute=MonsterAttribute.EARTH,
    type_=MonsterType.WARRIOR,
)

CELTIC_GUARDIAN = CardTemplate(
    name="Celtic Guardian",
    atk=1400,
    def_=1200,
    level=4,
    attribute=MonsterAttribute.EARTH,
    type_=MonsterType.WARRIOR,
)

WHITE_DUSTON = CardTemplate(
    name="White Duston",
    atk=0,
    def_=1000,
    level=1,
    attribute=MonsterAttribute.LIGHT,
    type_=MonsterType.FIEND,
)

PETIT_D = CardTemplate(
    name="Petit D",
    atk=1100,
    def_=700,
    level=3,
    attribute=MonsterAttribute.EARTH,
    type_=MonsterType.DINOSAUR,
)

# Additional common monsters for variety

MYSTICAL_ELF = CardTemplate(
    name="Mystical Elf",
    atk=800,
    def_=2000,
    level=4,
    attribute=MonsterAttribute.LIGHT,
    type_=MonsterType.SPELLCASTER,
)

DARK_MAGICIAN = CardTemplate(
    name="Dark Magician",
    atk=2500,
    def_=2100,
    level=7,
    attribute=MonsterAttribute.DARK,
    type_=MonsterType.SPELLCASTER,
)

SUMMONED_SKULL = CardTemplate(
    name="Summoned Skull",
    atk=2500,
    def_=1200,
    level=6,
    attribute=MonsterAttribute.DARK,
    type_=MonsterType.FIEND,
)

GAIA_THE_FIERCE_KNIGHT = CardTemplate(
    name="Gaia the Fierce Knight",
    atk=2300,
    def_=2100,
    level=7,
    attribute=MonsterAttribute.EARTH,
    type_=MonsterType.WARRIOR,
)

CURSE_OF_DRAGON = CardTemplate(
    name="Curse of Dragon",
    atk=2000,
    def_=1500,
    level=5,
    attribute=MonsterAttribute.DARK,
    type_=MonsterType.DRAGON,
)

WINGED_DRAGON_GUARDIAN = CardTemplate(
    name="Winged Dragon, Guardian of the Fortress #1",
    atk=1400,
    def_=1200,
    level=4,
    attribute=MonsterAttribute.WIND,
    type_=MonsterType.WINGED_BEAST,
)

BEAVER_WARRIOR = CardTemplate(
    name="Beaver Warrior",
    atk=1200,
    def_=1500,
    level=4,
    attribute=MonsterAttribute.EARTH,
    type_=MonsterType.BEAST_WARRIOR,
)

SILVER_FANG = CardTemplate(
    name="Silver Fang",
    atk=1200,
    def_=800,
    level=3,
    attribute=MonsterAttribute.EARTH,
    type_=MonsterType.BEAST,
)

KOUMORI_DRAGON = CardTemplate(
    name="Koumori Dragon",
    atk=1500,
    def_=1200,
    level=4,
    attribute=MonsterAttribute.DARK,
    type_=MonsterType.DRAGON,
)

ROGUE_DOLL = CardTemplate(
    name="Rogue Doll",
    atk=1600,
    def_=1000,
    level=4,
    attribute=MonsterAttribute.LIGHT,
    type_=MonsterType.SPELLCASTER,
)

ANSATSU = CardTemplate(
    name="Ansatsu",
    atk=1700,
    def_=1200,
    level=5,
    attribute=MonsterAttribute.EARTH,
    type_=MonsterType.WARRIOR,
)

WITTY_PHANTOM = CardTemplate(
    name="Witty Phantom",
    atk=1400,
    def_=1300,
    level=4,
    attribute=MonsterAttribute.DARK,
    type_=MonsterType.FIEND,
)


# ============================================================================
# CARD COLLECTIONS
# ============================================================================

# All available card templates
ALL_CARDS = [
    DRAGON_BLANC_AUX_YEUX_BLEUS,
    ELECTRO_DRAGONQUEUE,
    CRANE_INVOQUE,
    BATTLE_OX,
    AIX_RAIDER,
    CELTIC_GUARDIAN,
    WHITE_DUSTON,
    PETIT_D,
    MYSTICAL_ELF,
    DARK_MAGICIAN,
    SUMMONED_SKULL,
    GAIA_THE_FIERCE_KNIGHT,
    CURSE_OF_DRAGON,
    WINGED_DRAGON_GUARDIAN,
    BEAVER_WARRIOR,
    SILVER_FANG,
    KOUMORI_DRAGON,
    ROGUE_DOLL,
    ANSATSU,
    WITTY_PHANTOM,
]

# Cards by level for balanced deck building
LEVEL_1_CARDS = [WHITE_DUSTON]
LEVEL_3_CARDS = [PETIT_D, SILVER_FANG]
LEVEL_4_CARDS = [
    BATTLE_OX,
    AIX_RAIDER,
    CELTIC_GUARDIAN,
    MYSTICAL_ELF,
    WINGED_DRAGON_GUARDIAN,
    BEAVER_WARRIOR,
    KOUMORI_DRAGON,
    ROGUE_DOLL,
    WITTY_PHANTOM,
]
LEVEL_5_CARDS = [CURSE_OF_DRAGON, ANSATSU]
LEVEL_6_CARDS = [ELECTRO_DRAGONQUEUE, CRANE_INVOQUE, SUMMONED_SKULL]
LEVEL_7_CARDS = [DARK_MAGICIAN, GAIA_THE_FIERCE_KNIGHT]
LEVEL_8_CARDS = [DRAGON_BLANC_AUX_YEUX_BLEUS]


# ============================================================================
# DECK BUILDER FUNCTIONS
# ============================================================================

def create_balanced_deck(seed_offset: int = 0) -> List[MonsterCard]:
    """
    Create a balanced 40-card deck with real cards.
    
    Distribution:
    - 2x Level 1 (easy to summon)
    - 6x Level 3 (easy to summon)
    - 18x Level 4 (normal summon)
    - 6x Level 5 (tribute 1)
    - 4x Level 6 (tribute 1)
    - 2x Level 7 (tribute 2)
    - 2x Level 8 (tribute 2)
    Total: 40 cards
    
    Args:
        seed_offset: Starting ID for card instances
    
    Returns:
        List of 40 MonsterCard instances
    """
    deck = []
    cid = seed_offset
    
    # Level 1 (2 cards)
    for _ in range(2):
        deck.append(WHITE_DUSTON.create_instance(cid))
        cid += 1
    
    # Level 3 (6 cards)
    for i in range(6):
        template = LEVEL_3_CARDS[i % len(LEVEL_3_CARDS)]
        deck.append(template.create_instance(cid))
        cid += 1
    
    # Level 4 (18 cards) - bulk of the deck
    for i in range(18):
        template = LEVEL_4_CARDS[i % len(LEVEL_4_CARDS)]
        deck.append(template.create_instance(cid))
        cid += 1
    
    # Level 5 (6 cards)
    for i in range(6):
        template = LEVEL_5_CARDS[i % len(LEVEL_5_CARDS)]
        deck.append(template.create_instance(cid))
        cid += 1
    
    # Level 6 (4 cards)
    for i in range(4):
        template = LEVEL_6_CARDS[i % len(LEVEL_6_CARDS)]
        deck.append(template.create_instance(cid))
        cid += 1
    
    # Level 7 (2 cards)
    for i in range(2):
        template = LEVEL_7_CARDS[i % len(LEVEL_7_CARDS)]
        deck.append(template.create_instance(cid))
        cid += 1
    
    # Level 8 (2 cards)
    for i in range(2):
        deck.append(DRAGON_BLANC_AUX_YEUX_BLEUS.create_instance(cid))
        cid += 1
    
    return deck


def create_custom_deck(decklist: List[tuple], seed_offset: int = 0) -> List[MonsterCard]:
    """
    Create a custom deck from a decklist.
    
    Args:
        decklist: List of (CardTemplate, count) tuples
        seed_offset: Starting ID for card instances
    
    Returns:
        List of MonsterCard instances
    
    Example:
        >>> deck = create_custom_deck([
        ...     (DRAGON_BLANC_AUX_YEUX_BLEUS, 3),
        ...     (DARK_MAGICIAN, 3),
        ...     (CELTIC_GUARDIAN, 3),
        ... ])
    """
    deck = []
    cid = seed_offset
    
    for template, count in decklist:
        for _ in range(count):
            deck.append(template.create_instance(cid))
            cid += 1
    
    return deck


def create_starter_deck(seed_offset: int = 0) -> List[MonsterCard]:
    """
    Create a starter deck (40 cards) similar to Yugi's first deck.
    Focus on Level 4 monsters with some tribute monsters.
    
    Returns:
        List of 40 MonsterCard instances
    """
    decklist = [
        # Boss monsters (Level 7-8)
        (DARK_MAGICIAN, 1),
        (DRAGON_BLANC_AUX_YEUX_BLEUS, 1),
        (GAIA_THE_FIERCE_KNIGHT, 1),
        
        # Strong Level 6
        (SUMMONED_SKULL, 2),
        (CRANE_INVOQUE, 2),
        
        # Level 5
        (CURSE_OF_DRAGON, 3),
        
        # Level 4 (main deck)
        (CELTIC_GUARDIAN, 3),
        (BATTLE_OX, 3),
        (AIX_RAIDER, 3),
        (MYSTICAL_ELF, 3),
        (BEAVER_WARRIOR, 3),
        (WINGED_DRAGON_GUARDIAN, 2),
        (KOUMORI_DRAGON, 2),
        (ROGUE_DOLL, 2),
        
        # Level 3
        (SILVER_FANG, 3),
        (PETIT_D, 3),
        
        # Level 1
        (WHITE_DUSTON, 3),
    ]
    
    return create_custom_deck(decklist, seed_offset)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_low_level_deck() -> List[MonsterCard]:
    """
    Create a deck with ONLY Level 4 and below monsters.
    Perfect for training since all cards can be Normal Summoned without tribute.
    
    Returns:
        List of 40 MonsterCard instances (Level 1-4 only)
    """
    # All Level 4 and below cards
    low_level_templates = [
        # Level 4 - Strong
        BATTLE_OX,           # 1700 ATK
        AIX_RAIDER,          # 1700 ATK
        ROGUE_DOLL,          # 1600 ATK
        KOUMORI_DRAGON,      # 1500 ATK
        
        # Level 4 - Medium
        CELTIC_GUARDIAN,     # 1400 ATK
        WINGED_DRAGON_GUARDIAN,  # 1400 ATK
        BEAVER_WARRIOR,      # 1200 ATK
        
        # Level 4 - Defense
        MYSTICAL_ELF,        # 800 ATK / 2000 DEF
        
        # Level 3-1
        PETIT_D,             # 1100 ATK, Level 3
        WHITE_DUSTON,        # 0 ATK, Level 1
    ]
    
    deck = []
    for i in range(40):
        # Pick random template
        template = random.choice(low_level_templates)
        # Create instance with unique ID
        card = template.create_instance(cid=100 + i, location=Zone.DECK)
        deck.append(card)
    
    return deck


def print_deck_stats(deck: List[MonsterCard]) -> None:
    """Print statistics about a deck."""
    print(f"\n{'='*60}")
    print(f"DECK STATISTICS ({len(deck)} cards)")
    print(f"{'='*60}")
    
    # Level distribution
    levels = {}
    for card in deck:
        levels[card.level] = levels.get(card.level, 0) + 1
    
    print("\nLevel Distribution:")
    for level in sorted(levels.keys()):
        count = levels[level]
        bar = "█" * (count // 2)
        print(f"  Level {level}: {count:2d} cards {bar}")
    
    # ATK distribution
    print("\nATK Distribution:")
    atk_ranges = {
        "0-999": 0,
        "1000-1499": 0,
        "1500-1999": 0,
        "2000-2499": 0,
        "2500+": 0,
    }
    for card in deck:
        if card.atk < 1000:
            atk_ranges["0-999"] += 1
        elif card.atk < 1500:
            atk_ranges["1000-1499"] += 1
        elif card.atk < 2000:
            atk_ranges["1500-1999"] += 1
        elif card.atk < 2500:
            atk_ranges["2000-2499"] += 1
        else:
            atk_ranges["2500+"] += 1
    
    for range_name, count in atk_ranges.items():
        if count > 0:
            bar = "█" * (count // 2)
            print(f"  {range_name:12s}: {count:2d} cards {bar}")
    
    # Type distribution
    print("\nType Distribution:")
    types = {}
    for card in deck:
        types[card.type_.value] = types.get(card.type_.value, 0) + 1
    
    for type_name in sorted(types.keys()):
        count = types[type_name]
        print(f"  {type_name:15s}: {count:2d} cards")
    
    print(f"{'='*60}\n")


if __name__ == "__main__":
    # Demo: Create and display different decks
    print("Creating balanced deck...")
    balanced = create_balanced_deck()
    print_deck_stats(balanced)
    
    print("\nCreating starter deck...")
    starter = create_starter_deck()
    print_deck_stats(starter)
    
    print("\nSample cards:")
    for i in range(min(5, len(balanced))):
        card = balanced[i]
        print(f"  {card.name} (Lvl {card.level}): ATK {card.atk} / DEF {card.def_}")
