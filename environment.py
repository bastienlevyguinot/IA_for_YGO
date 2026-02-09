"""
Minimal Yu-Gi-Oh style game model primitives (Python 3.9 compatible).

This file intentionally does NOT implement full Yu-Gi-Oh rules. It provides
clean building blocks you can later wrap into a Gymnasium environment:

- Card hierarchy: Monster / Spell / Trap
- Player zones + basic actions: shuffle, draw, summon/set, send to graveyard
- Board: holds 2 players + minimal turn state


Features : Phase, CardType, Zone, PositionMonster, PositionSpellTrap, SpellKind, TrapKind, MonsterAttribut, MonsterType
Cards : MonsterCard, SpellCard, TrapCard 

"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from typing import Deque, List, Optional, Tuple
import random


# -----------------------------
# Enums / types
# -----------------------------

class Phase(str, Enum):
    DRAW = "draw"
    STANDBY = "standby"
    MAIN_1 = "main_1"
    BATTLE = "battle"
    MAIN_2 = "main_2"
    END = "end"

class CardType(str, Enum):
    MONSTER = "monster"
    SPELL = "spell"
    TRAP = "trap"


class Zone(str, Enum):
    DECK = "deck"
    HAND = "hand"
    GRAVEYARD = "graveyard"
    BANISHED = "banished"
    EXTRA_DECK = "extra_deck"
    MONSTER_ZONE = "monster_zone"
    SPELL_TRAP_ZONE = "spell_trap_zone"
    FIELD_ZONE = "field_zone"


class PositionMonster(str, Enum):
    """Position enum for monster cards only."""
    FACE_UP_ATTACK = "face_up_attack"
    FACE_UP_DEFENSE = "face_up_defense"
    FACE_DOWN_DEFENSE = "face_down_defense"


# ====================================================================
# SPELL/TRAP SUPPORT (COMMENTED OUT - MONSTERS ONLY FOR NOW)
# ====================================================================
# class PositionSpellTrap(str, Enum):
#     FACE_UP = "face_up"
#     SET = "set"
# 
# 
# class SpellKind(str, Enum):
#     NORMAL = "normal"
#     CONTINUOUS = "continuous"
#     FIELD = "field"
#     EQUIP = "equip"
#     QUICK_PLAY = "quick_play"
#     RITUAL = "ritual"
# 
# 
# class TrapKind(str, Enum):
#     NORMAL = "normal"
#     CONTINUOUS = "continuous"
#     COUNTER = "counter"
# ====================================================================


class MonsterAttribute(str, Enum):
    DARK = "dark"
    LIGHT = "light"
    EARTH = "earth"
    WATER = "water"
    FIRE = "fire"
    WIND = "wind"
    DIVINE = "divine"


class MonsterType(str, Enum):
    """Monster 'type/race' list provided by you (includes Rush Duel races)."""

    AQUA = "Aqua"
    BEAST = "Beast"
    BEAST_WARRIOR = "Beast-Warrior"
    CELESTIAL_WARRIOR = "Celestial Warrior"
    CYBERSE = "Cyberse"
    CYBORG = "Cyborg"
    DINOSAUR = "Dinosaur"
    DIVINE_BEAST = "Divine-Beast"
    DRAGON = "Dragon"
    FAIRY = "Fairy"
    FIEND = "Fiend"
    FISH = "Fish"
    GALAXY = "Galaxy"
    HIGH_DRAGON = "High Dragon"
    ILLUSION = "Illusion"
    INSECT = "Insect"
    MACHINE = "Machine"
    PLANT = "Plant"
    PSYCHIC = "Psychic"
    PYRO = "Pyro"
    REPTILE = "Reptile"
    ROCK = "Rock"
    SEA_SERPENT = "Sea Serpent"
    SPELLCASTER = "Spellcaster"
    THUNDER = "Thunder"
    WARRIOR = "Warrior"
    WINGED_BEAST = "Winged Beast"
    WYRM = "Wyrm"
    ZOMBIE = "Zombie"


# -----------------------------
# Cards
# -----------------------------


@dataclass(frozen=True)
class Card:
    """Base card model. Instances are immutable; game state lives in zones."""

    cid: int
    name: str
    card_type: CardType

    def short(self) -> str:
        return f"{self.name}#{self.cid}"
        

@dataclass(frozen=True)
class MonsterCard(Card):
    Location : Zone
    atk: int
    def_: int
    level: int
    type_: MonsterType 
    attribute: MonsterAttribute
    position: PositionMonster

    def __post_init__(self) -> None:
        if self.card_type != CardType.MONSTER:
            raise ValueError("MonsterCard.card_type must be CardType.MONSTER")


# ====================================================================
# SPELL/TRAP CARDS (COMMENTED OUT - MONSTERS ONLY FOR NOW)
# ====================================================================
# @dataclass(frozen=True)
# class SpellCard(Card):
#     kind: SpellKind = SpellKind.NORMAL
#     position : PositionSpellTrap
# 
#     def __post_init__(self) -> None:
#         if self.card_type != CardType.SPELL:
#             raise ValueError("SpellCard.card_type must be CardType.SPELL")
# 
# 
# @dataclass(frozen=True)
# class TrapCard(Card):
#     kind: TrapKind = TrapKind.NORMAL
#     position : PositionSpellTrap
# 
#     def __post_init__(self) -> None:
#         if self.card_type != CardType.TRAP:
#             raise ValueError("TrapCard.card_type must be CardType.TRAP")
# ====================================================================


# -----------------------------
# Field objects (cards placed on the board)
# -----------------------------


@dataclass
class MonsterOnField:
    card: MonsterCard
    position: PositionMonster = PositionMonster.FACE_UP_ATTACK
    has_attacked: bool = False  # Track if monster attacked this turn


# ====================================================================
# SPELL/TRAP ON FIELD (COMMENTED OUT - MONSTERS ONLY FOR NOW)
# ====================================================================
# @dataclass
# class SpellTrapOnField:
#     card: Card  # SpellCard or TrapCards
#     position: PositionSpellTrap = PositionSpellTrap.SET
# ====================================================================


# -----------------------------
# Player
# -----------------------------


@dataclass
class Player:
    name: str
    life_points: int = 8000

    deck: Deque[Card] = field(default_factory=deque)
    extra_deck: Deque[Card] = field(default_factory=deque)

    hand: List[Card] = field(default_factory=list)
    graveyard: List[Card] = field(default_factory=list)
    banished: List[Card] = field(default_factory=list)

    monster_zones: List[Optional[MonsterOnField]] = field(
        default_factory=lambda: [None, None, None, None, None]
    )
    # ====== SPELL/TRAP ZONES (COMMENTED OUT - MONSTERS ONLY) ======
    # spell_trap_zones: List[Optional[SpellTrapOnField]] = field(
    #     default_factory=lambda: [None, None, None, None, None]
    # )
    # field_zone: Optional[SpellTrapOnField] = None
    # ================================================================

    normal_summon_used: bool = False

    # --- basics ---
    def shuffle_deck(self, rng: Optional[random.Random] = None) -> None:
        r = rng or random
        cards = list(self.deck)
        r.shuffle(cards)
        self.deck = deque(cards)

    def draw(self, n: int = 1) -> List[Card]:
        drawn: List[Card] = []
        for _ in range(n):
            if not self.deck:
                break
            c = self.deck.popleft()
            self.hand.append(c)
            drawn.append(c)
        return drawn

    def take_damage(self, amount: int) -> None:
        self.life_points = max(0, self.life_points - amount)

    # --- zone helpers ---
    def _first_empty_monster_zone(self) -> Optional[int]:
        for i, slot in enumerate(self.monster_zones):
            if slot is None:
                return i
        return None

    # ====== SPELL/TRAP HELPER (COMMENTED OUT - MONSTERS ONLY) ======
    # def _first_empty_spell_trap_zone(self) -> Optional[int]:
    #     for i, slot in enumerate(self.spell_trap_zones):
    #         if slot is None:
    #             return i
    #     return None
    # ================================================================

    # --- simplified actions ---
    def normal_summon_from_hand(self, hand_index: int, position: PositionMonster = PositionMonster.FACE_UP_ATTACK) -> int:
        """Normal Summon: limited to 1 per turn."""
        if self.normal_summon_used:
            raise ValueError("Normal summon already used this turn.")
        if not (0 <= hand_index < len(self.hand)):
            raise IndexError("Invalid hand_index")
        card = self.hand[hand_index]
        if not isinstance(card, MonsterCard):
            raise ValueError("Selected hand card is not a MonsterCard")

        z = self._first_empty_monster_zone()
        if z is None:
            raise ValueError("No empty monster zone")

        self.hand.pop(hand_index)
        self.monster_zones[z] = MonsterOnField(card=card, position=position)
        self.normal_summon_used = True
        return z

    def tribute_summon_from_hand(
        self, 
        hand_index: int, 
        tribute_zone_indices: List[int],
        position: PositionMonster = PositionMonster.FACE_UP_ATTACK
    ) -> int:
        """
        Tribute Summon: Summon a high-level monster by tributing monsters on field.
        
        Rules:
        - Level 5-6: Requires 1 tribute
        - Level 7+: Requires 2 tributes
        - Counts as Normal Summon (can only do once per turn)
        
        Args:
            hand_index: Index of monster in hand to summon
            tribute_zone_indices: List of monster zone indices to tribute
            position: Position to summon in
        
        Returns:
            Zone index where monster was summoned
        """
        if self.normal_summon_used:
            raise ValueError("Normal summon already used this turn")
        
        if not (0 <= hand_index < len(self.hand)):
            raise IndexError("Invalid hand_index")
        
        card = self.hand[hand_index]
        if not isinstance(card, MonsterCard):
            raise ValueError("Selected hand card is not a MonsterCard")
        
        # Determine required tributes
        if card.level <= 4:
            required_tributes = 0
        elif card.level <= 6:
            required_tributes = 1
        else:  # Level 7+
            required_tributes = 2
        
        if len(tribute_zone_indices) != required_tributes:
            raise ValueError(f"Level {card.level} requires {required_tributes} tribute(s)")
        
        # Validate tribute zones
        for zone_idx in tribute_zone_indices:
            if not (0 <= zone_idx < len(self.monster_zones)):
                raise IndexError(f"Invalid monster zone index: {zone_idx}")
            if self.monster_zones[zone_idx] is None:
                raise ValueError(f"No monster in zone {zone_idx} to tribute")
        
        # Find empty zone for summoning
        z = self._first_empty_monster_zone()
        if z is None:
            raise ValueError("No empty monster zone")
        
        # Tribute monsters (send to graveyard)
        for zone_idx in sorted(tribute_zone_indices, reverse=True):
            tributed_card = self.monster_zones[zone_idx].card
            self.graveyard.append(tributed_card)
            self.monster_zones[zone_idx] = None
        
        # Summon the monster
        self.hand.pop(hand_index)
        self.monster_zones[z] = MonsterOnField(card=card, position=position)
        self.normal_summon_used = True
        
        return z

    def special_summon_from_hand(self, hand_index: int, position: PositionMonster = PositionMonster.FACE_UP_ATTACK) -> int:
        """Special Summon from hand: unlimited per turn (via card effects)."""
        if not (0 <= hand_index < len(self.hand)):
            raise IndexError("Invalid hand_index")
        card = self.hand[hand_index]
        if not isinstance(card, MonsterCard):
            raise ValueError("Selected hand card is not a MonsterCard")

        z = self._first_empty_monster_zone()
        if z is None:
            raise ValueError("No empty monster zone")

        self.hand.pop(hand_index)
        self.monster_zones[z] = MonsterOnField(card=card, position=position)
        # Note: does NOT set self.normal_summon_used = True
        return z

    def special_summon_from_graveyard(self, grave_index: int, position: PositionMonster = PositionMonster.FACE_UP_ATTACK) -> int:
        """Special Summon from graveyard (e.g., Monster Reborn effect)."""
        if not (0 <= grave_index < len(self.graveyard)):
            raise IndexError("Invalid graveyard index")
        card = self.graveyard[grave_index]
        if not isinstance(card, MonsterCard):
            raise ValueError("Selected card is not a MonsterCard")

        z = self._first_empty_monster_zone()
        if z is None:
            raise ValueError("No empty monster zone")

        self.graveyard.pop(grave_index)
        self.monster_zones[z] = MonsterOnField(card=card, position=position)
        return z

    def special_summon_from_deck(self, deck_index: int, position: PositionMonster = PositionMonster.FACE_UP_ATTACK) -> int:
        """Special Summon from deck (e.g., certain card effects)."""
        if not (0 <= deck_index < len(self.deck)):
            raise IndexError("Invalid deck index")
        card = list(self.deck)[deck_index]
        if not isinstance(card, MonsterCard):
            raise ValueError("Selected card is not a MonsterCard")

        z = self._first_empty_monster_zone()
        if z is None:
            raise ValueError("No empty monster zone")

        # Remove from deck (convert to list, remove, convert back)
        deck_list = list(self.deck)
        deck_list.pop(deck_index)
        self.deck = deque(deck_list)
        shuffle_deck()
        
        self.monster_zones[z] = MonsterOnField(card=card, position=position)
        return z

    # ====== SET SPELL/TRAP (COMMENTED OUT - MONSTERS ONLY) ======
    # def set_spell_trap_from_hand(self, hand_index: int) -> int:
    #     if not (0 <= hand_index < len(self.hand)):
    #         raise IndexError("Invalid hand_index")
    #     card = self.hand[hand_index]
    #     if not isinstance(card, (SpellCard, TrapCard)):
    #         raise ValueError("Selected hand card is not a SpellCard/TrapCard")
    # 
    #     z = self._first_empty_spell_trap_zone()
    #     if z is None:
    #         raise ValueError("No empty spell/trap zone")
    # 
    #     self.hand.pop(hand_index)
    #     self.spell_trap_zones[z] = SpellTrapOnField(card=card, position=PositionSpellTrap.SET)
    #     return z
    # ================================================================

    def send_from_field_to_graveyard(self, zone: Zone, index: Optional[int] = None) -> Card:
        card: Optional[Card] = None
        if zone == Zone.MONSTER_ZONE:
            if index is None or not (0 <= index < 5):
                raise IndexError("Monster zone index required (0..4)")
            slot = self.monster_zones[index]
            if slot is None:
                raise ValueError("No monster in that zone")
            card = slot.card
            self.monster_zones[index] = None
        elif zone == Zone.SPELL_TRAP_ZONE:
            if index is None or not (0 <= index < 5):
                raise IndexError("Spell/Trap zone index required (0..4)")
            slot = self.spell_trap_zones[index]
            if slot is None:
                raise ValueError("No spell/trap in that zone")
            card = slot.card
            self.spell_trap_zones[index] = None
        elif zone == Zone.FIELD_ZONE:
            if self.field_zone is None:
                raise ValueError("No field card")
            card = self.field_zone.card
            self.field_zone = None
        else:
            raise ValueError(f"Unsupported zone for field removal: {zone}")

        self.graveyard.append(card)
        return card


# -----------------------------
# Board
# -----------------------------


@dataclass
class Board:
    players: Tuple[Player, Player]
    turn: int = 1
    current_player: int = 0  # 0 or 1
    phase: Phase = Phase.DRAW
    first_turn_of_duel: bool = True

    def opponent_index(self) -> int:
        return 1 - self.current_player

    def cur(self) -> Player:
        return self.players[self.current_player]

    def opp(self) -> Player:
        return self.players[self.opponent_index()]

    def next_phase(self) -> None:
        """Advance to the next phase in turn sequence."""
        phase_order = [Phase.DRAW, Phase.STANDBY, Phase.MAIN_1, Phase.BATTLE, Phase.MAIN_2, Phase.END]
        try:
            idx = phase_order.index(self.phase)
            if idx + 1 < len(phase_order):
                self.phase = phase_order[idx + 1]
            else:
                # End of turn, switch player
                self.next_turn()
        except ValueError:
            self.phase = Phase.DRAW

    def next_turn(self) -> None:
        self.turn += 1
        self.current_player = 1 - self.current_player
        self.phase = Phase.DRAW
        self.first_turn_of_duel = False
        self.cur().normal_summon_used = False
        
        # Reset attack flags for all monsters on field (both players)
        for player in self.players:
            for monster_slot in player.monster_zones:
                if monster_slot is not None:
                    monster_slot.has_attacked = False

    def check_win_condition(self) -> Optional[int]:
        """Check if a player has won. Returns winner index (0/1) or None."""
        if self.players[0].life_points <= 0 and self.players[1].life_points <= 0:
            return None  # draw
        if self.players[0].life_points <= 0:
            return 1
        if self.players[1].life_points <= 0:
            return 0
        # Deck out: if a player must draw but has no cards
        # (we'll check this in the draw phase logic in the env)
        return None

    def conduct_battle(self, attacker_zone_idx: int, target_zone_idx: Optional[int] = None) -> Tuple[int, int]:
        """Conduct a battle between attacker and target (or direct attack).

        Returns (damage_to_current_player, damage_to_opponent)
        """
        attacker_slot = self.cur().monster_zones[attacker_zone_idx]
        if attacker_slot is None:
            raise ValueError("No monster in attacker zone")
        if attacker_slot.position != PositionMonster.FACE_UP_ATTACK:
            raise ValueError("Attacker must be in face-up attack position")
        if attacker_slot.has_attacked:
            raise ValueError("Monster has already attacked this turn")
        
        # Mark monster as having attacked IMMEDIATELY (before it can be destroyed)
        attacker_slot.has_attacked = True

        attacker = attacker_slot.card
        atk = attacker.atk

        # Direct attack
        if target_zone_idx is None:
            self.opp().take_damage(atk)
            return (0, atk)

        # Attack a monster
        target_slot = self.opp().monster_zones[target_zone_idx]
        if target_slot is None:
            raise ValueError("No monster in target zone")

        # Flip face-down monsters face-up
        if target_slot.position == PositionMonster.FACE_DOWN_DEFENSE:
            target_slot.position = PositionMonster.FACE_UP_DEFENSE

        target = target_slot.card
        if not isinstance(target, MonsterCard):
            raise ValueError("Target is not a monster")

        damage_to_cur = 0
        damage_to_opp = 0

        if target_slot.position == PositionMonster.FACE_UP_ATTACK:
            # ATK vs ATK
            if atk > target.atk:
                damage_to_opp = atk - target.atk
                self.opp().send_from_field_to_graveyard(Zone.MONSTER_ZONE, target_zone_idx)
            elif atk < target.atk:
                damage_to_cur = target.atk - atk
                self.cur().send_from_field_to_graveyard(Zone.MONSTER_ZONE, attacker_zone_idx)
            else:
                # Equal: both destroyed
                self.cur().send_from_field_to_graveyard(Zone.MONSTER_ZONE, attacker_zone_idx)
                self.opp().send_from_field_to_graveyard(Zone.MONSTER_ZONE, target_zone_idx)
        else:
            # ATK vs DEF (target in defense)
            if atk > target.defense:
                self.opp().send_from_field_to_graveyard(Zone.MONSTER_ZONE, target_zone_idx)
            elif atk < target.defense:
                damage_to_cur = target.defense - atk

        if damage_to_cur > 0:
            self.cur().take_damage(damage_to_cur)
        if damage_to_opp > 0:
            self.opp().take_damage(damage_to_opp)

        return (damage_to_cur, damage_to_opp)


__all__ = [
    "CardType",
    "Zone",
    "PositionMonster",
    # "PositionSpellTrap",  # COMMENTED OUT - MONSTERS ONLY
    "Phase",
    # "SpellKind",  # COMMENTED OUT - MONSTERS ONLY
    # "TrapKind",  # COMMENTED OUT - MONSTERS ONLY
    "MonsterAttribute",
    "MonsterType",
    "Card",
    "MonsterCard",
    # "SpellCard",  # COMMENTED OUT - MONSTERS ONLY
    # "TrapCard",  # COMMENTED OUT - MONSTERS ONLY
    "MonsterOnField",
    # "SpellTrapOnField",  # COMMENTED OUT - MONSTERS ONLY
    "Player",
    "Board",
]

