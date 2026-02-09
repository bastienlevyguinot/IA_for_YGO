# 🧠 État (State) et Actions du DQN Yu-Gi-Oh!

Ce document détaille précisément ce que le DQN **voit** (observation) et **peut faire** (actions).

---

## 📊 OBSERVATION (State) - 170 dimensions

Le DQN reçoit un vecteur de **170 valeurs** normalisées (entre 0 et 1), représentant l'état complet du jeu.

### 🔵 **Section 1 : Joueur courant (Agent)** - 113 dimensions

#### Informations générales (10 dims)
| Feature | Dims | Range | Description |
|---------|------|-------|-------------|
| **Life Points** | 1 | 0-1 | LP / 8000 |
| **Deck size** | 1 | 0-1 | Cards remaining / 60 |
| **Normal summon used** | 1 | 0/1 | Flag booléen |
| **Phase** (one-hot) | 6 | 0/1 | [Draw, Standby, Main1, Battle, Main2, End] |
| **Turn number** | 1 | 0-1 | Turn / 100 |

#### Main (70 dims = 10 slots × 7 features)
Pour chaque carte en main (max 10) :
| Feature | Range | Description |
|---------|-------|-------------|
| Occupied | 0/1 | Slot occupé ? |
| Is monster | 0/1 | C'est un monstre ? |
| Is spell | 0 | **Toujours 0** (pas de spells) |
| Is trap | 0 | **Toujours 0** (pas de traps) |
| ATK | 0-1 | ATK / 8000 |
| DEF | 0-1 | DEF / 8000 |
| Level | 0-1 | Level / 12 |

**Exemple** : Main = [Dragon Blanc (3000 ATK), Celtic Guardian (1400 ATK)]
```
Slot 0: [1, 1, 0, 0, 0.375, 0.312, 0.667]  # Dragon Blanc
Slot 1: [1, 1, 0, 0, 0.175, 0.150, 0.333]  # Celtic Guardian
Slot 2-9: [0, 0, 0, 0, 0, 0, 0]            # Vides
```

#### Zones de monstres (30 dims = 5 zones × 6 features)
Pour chaque zone :
| Feature | Range | Description |
|---------|-------|-------------|
| Occupied | 0/1 | Zone occupée ? |
| ATK | 0-1 | ATK / 8000 |
| DEF | 0-1 | DEF / 8000 |
| Level | 0-1 | Level / 12 |
| Position code | 0/0.33/0.66 | 0=ATK, 0.33=DEF face-up, 0.66=DEF face-down |
| Face up | 0/1 | Visible ? |

#### Zones Spell/Trap (10 dims) - **NON UTILISÉ**
Réservé pour future extension (actuellement rempli de zéros).

---

### 🔴 **Section 2 : Adversaire (Bot)** - 43 dimensions

#### Informations générales (3 dims)
| Feature | Range | Description |
|---------|-------|-------------|
| **Life Points** | 0-1 | LP / 8000 |
| **Hand size** | 0-1 | Nombre de cartes / 10 |
| **Deck size** | 0-1 | Cards remaining / 60 |

⚠️ **Information cachée** : On ne voit PAS les cartes exactes dans la main adverse

#### Zones de monstres adverses (30 dims = 5 zones × 6 features)
Même structure que joueur, mais :
- Si **face-up** : ATK/DEF/Level visibles
- Si **face-down** : Seulement position visible (0.66)

#### Zones Spell/Trap adverses (10 dims) - **NON UTILISÉ**
Réservé pour future extension.

---

### 📐 **Résumé des dimensions**

```
┌─────────────────────────────────────┐
│ OBSERVATION TOTALE : 170 dimensions │
├─────────────────────────────────────┤
│ Joueur (Agent)            : 113     │
│   - Info générale         :  10     │
│   - Main (10×7)           :  70     │
│   - Monster zones (5×6)   :  30     │
│   - Spell/Trap zones      :  10     │
│                                     │
│ Adversaire (Bot)          :  43     │
│   - Info générale         :   3     │
│   - Monster zones (5×6)   :  30     │
│   - Spell/Trap zones      :  10     │
│                                     │
│ Padding/Future            :  14     │
└─────────────────────────────────────┘
```

---

## 🎮 ACTIONS - 85 actions possibles

Le DQN peut choisir parmi **85 actions discrètes** (indexées 0-84).

### 📋 **Tableau des actions**

| Index | Type | Description | Utilisable quand ? |
|-------|------|-------------|-------------------|
| **0** | Meta | **End Phase** | Toujours |
| **1** | Meta | **Pass** (no-op) | Toujours |
| **2-9** | - | *Réservé* | - |
| **10-19** | Summon | Invoquer main[0-9] en **ATK** | Main Phase, summon non-utilisé, Level ≤4 |
| **20-29** | Summon | Invoquer main[0-9] en **DEF** | Main Phase, summon non-utilisé, Level ≤4 |
| **30-39** | Set | Poser main[0-9] face-down | Main Phase, summon non-utilisé |
| **40-49** | - | *(Spell/Trap - désactivé)* | - |
| **50-54** | Position | Changer position zone[0-4] | Main Phase, monstre face-up |
| **55-79** | Attack | Attaquer zone[i] → cible[j] | Battle Phase, pas 1er tour |
| **80-84** | Attack | Attaque directe zone[0-4] | Battle Phase, pas 1er tour, aucun monstre adverse |

---

### 🔢 **Détail des actions d'attaque (55-79)**

Les 25 actions sont encodées comme : `55 + (attaquant × 5) + cible`

**Exemple** :
- Action 55 : Zone 0 attaque cible 0
- Action 56 : Zone 0 attaque cible 1
- Action 57 : Zone 0 attaque cible 2
- ...
- Action 60 : Zone 1 attaque cible 0
- ...
- Action 79 : Zone 4 attaque cible 4

```python
# Formule de décodage
attacker_idx = (action - 55) // 5  # 0-4
target_idx = (action - 55) % 5     # 0-4
```

---

## 🎯 **Action Masking (Crucial !)**

⚠️ **Pas toutes les actions sont toujours légales !**

À chaque step, l'environnement fournit `legal_actions` : liste des actions valides.

### Exemples de masquage :

#### **Main Phase 1, début de tour**
```python
legal_actions = [
    0,      # End phase
    1,      # Pass
    10-15,  # Summon monstres en main (si Level ≤4)
    20-25,  # Summon DEF
    30-35,  # Set monster
]
```

#### **Battle Phase**
```python
legal_actions = [
    0,      # End phase
    1,      # Pass
    55-79,  # Attaques (si monstres peuvent attaquer)
    80-84,  # Attaques directes (si aucun monstre adverse)
]
```

#### **Pourquoi c'est crucial ?**
- Sans masking : Agent perd du temps à essayer des actions illégales
- Avec masking : **-10.0 reward** + épisode terminé si action illégale
- Le DQN doit **apprendre à respecter les règles**

---

## 🧪 **Exemple concret**

### Situation :
```
Agent :
  - LP: 8000
  - Main: [Dragon Blanc (Lvl 8), Celtic Guardian (Lvl 4)]
  - Terrain: Zone 0 = Celtic Guardian (1400 ATK, face-up)
  
Bot :
  - LP: 6000
  - Main: 3 cartes (cachées)
  - Terrain: Zone 0 = Monster face-down
```

### État encodé (extrait) :
```python
obs[0] = 1.0         # LP: 8000/8000
obs[1] = 0.58        # Deck: 35/60
obs[2] = 1.0         # Normal summon utilisé
obs[3:9] = [0,0,1,0,0,0]  # Phase: Main 1
obs[10] = 0.05       # Turn: 5/100

# Main
obs[11:18] = [1, 1, 0, 0, 0.375, 0.312, 0.667]  # Dragon Blanc
obs[18:25] = [1, 1, 0, 0, 0.175, 0.150, 0.333]  # Celtic Guardian
...

# Terrain
obs[81:87] = [1, 0.175, 0.150, 0.333, 0.0, 1.0]  # Celtic Guardian ATK
...

# Adversaire
obs[123] = 0.75      # LP bot: 6000/8000
obs[124] = 0.3       # Main bot: 3 cartes
...
obs[156:162] = [1, 0, 0, 0, 0.66, 0.0]  # Monstre face-down (stats invisibles)
```

### Actions légales :
```python
legal_actions = [
    0,      # End phase (passer à Battle Phase)
    1,      # Pass
    50,     # Changer position de Celtic Guardian (ATK → DEF)
    # Pas d'invocations (normal summon déjà utilisé)
]
```

### Ce que le DQN choisit :
```python
Q-values = model(obs)  # [170] → [85]
# Q-values = [0.5, 0.2, ..., 0.1, ...]

# Masking des actions illégales
masked_Q = [-inf, -inf, ..., 0.5 (action 0), 0.2 (action 1), ..., 0.1 (action 50)]

# Choix : argmax(masked_Q)
action = 0  # End phase (Q = 0.5)
```

---

## 📚 **Comparaison avec autres environnements**

| Environnement | State dims | Actions | Masking ? |
|---------------|-----------|---------|-----------|
| **CartPole** | 4 | 2 | ❌ Non |
| **LunarLander** | 8 | 4 | ❌ Non |
| **Yu-Gi-Oh!** | **170** | **85** | ✅ **OUI** (crucial) |

**Complexité relative** : Yu-Gi-Oh! est ~**40× plus complexe** que CartPole !

---

## 🎓 **Implications pour l'apprentissage**

### Défis :
1. **Grand espace d'état** : 170 dimensions → Besoin de plus de neurones
2. **Grand espace d'actions** : 85 actions → Exploration difficile
3. **Action masking** : L'agent doit respecter les règles
4. **POMDP** : Main adverse cachée → Incertitude

### Solutions :
- ✅ **Réseau plus profond** : 256→256→128→85 (vs 128→128→4 pour CartPole)
- ✅ **Action masking** : Seulement actions légales sélectionnables
- ✅ **Reward shaping** : Guider l'apprentissage avec rewards intermédiaires
- ✅ **Training long** : 2000+ épisodes (vs 500 pour CartPole)

---

## 💡 **Conseils d'optimisation**

### Visualiser l'état :
```python
# Decoder une observation
obs = env.reset()[0]
print(f"Agent LP: {obs[0] * 8000:.0f}")
print(f"Phase: {np.argmax(obs[3:9])}")  # 0=Draw, 2=Main1, 3=Battle
print(f"Monsters in hand: {np.sum(obs[11::7][:10])}")  # Compte les cartes
```

### Analyser les Q-values :
```python
with torch.no_grad():
    q_values = model(torch.from_numpy(obs))
    print(f"Top 5 actions: {torch.topk(q_values, 5)}")
```

### Débugger le masking :
```python
legal = env.info["legal_actions"]
print(f"Actions légales: {[decode_action(a) for a in legal]}")
```

---

## 🔗 **Fichiers concernés**

- **État** : `yugioh_env.py` → `encode_state()` (ligne 129)
- **Actions** : `yugioh_env.py` → `decode_action()` (ligne 72)
- **Masking** : `yugioh_env.py` → `_get_legal_actions()` (ligne 384)
- **DQN** : `IA_Training_YGO_DQN.py` → `DQN` class (ligne 48)

---

**Résumé** : Le DQN voit un état très riche (170 dimensions) et doit choisir parmi 85 actions, tout en respectant les règles du jeu via action masking. C'est un problème complexe qui nécessite un apprentissage long et une architecture adaptée ! 🚀
