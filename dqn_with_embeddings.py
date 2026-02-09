"""
DQN Architecture with Card Embeddings for Yu-Gi-Oh!

This module implements a DQN that uses card embeddings instead of numerical stats,
allowing the network to learn card-specific representations and handle card effects.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple


class DQN_Embeddings(nn.Module):
    """
    Deep Q-Network with card embeddings.
    
    Architecture:
    1. Card IDs → Embedding layer → Dense vectors
    2. Numeric state → Direct input
    3. Concatenate embeddings + numeric → FC layers → Q-values
    """
    
    def __init__(
        self,
        num_cards: int = 200,           # Max number of unique cards
        card_embedding_dim: int = 32,   # Embedding size per card
        numeric_state_dim: int = 50,    # Numeric features (LP, phase, etc.)
        num_card_positions: int = 20,   # Hand + field positions
        action_size: int = 85,          # Output Q-values
    ):
        super(DQN_Embeddings, self).__init__()
        
        self.num_cards = num_cards
        self.card_embedding_dim = card_embedding_dim
        self.numeric_state_dim = numeric_state_dim
        self.num_card_positions = num_card_positions
        
        # Card embedding layer
        # padding_idx=0 means card_id=0 (empty) will have zero embedding
        self.card_embedding = nn.Embedding(
            num_embeddings=num_cards,
            embedding_dim=card_embedding_dim,
            padding_idx=0
        )
        
        # Initialize embeddings with small random values
        nn.init.normal_(self.card_embedding.weight, mean=0.0, std=0.1)
        
        # Total input size after concatenation
        # Numeric: 50
        # Card embeddings: 20 positions × 32 dims = 640
        # Total: 690
        total_input_size = numeric_state_dim + (num_card_positions * card_embedding_dim)
        
        # Fully connected layers
        self.fc1 = nn.Linear(total_input_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, action_size)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, numeric_state: torch.Tensor, card_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            numeric_state: [batch_size, numeric_state_dim] - Numerical features
            card_ids: [batch_size, num_card_positions] - Card IDs (0 = empty)
        
        Returns:
            Q-values: [batch_size, action_size]
        """
        batch_size = numeric_state.size(0)
        
        # Embed cards: [batch, num_positions] → [batch, num_positions, embedding_dim]
        card_embeds = self.card_embedding(card_ids)
        
        # Flatten embeddings: [batch, num_positions, embedding_dim] → [batch, num_positions * embedding_dim]
        card_embeds_flat = card_embeds.view(batch_size, -1)
        
        # Concatenate numeric state and card embeddings
        x = torch.cat([numeric_state, card_embeds_flat], dim=1)
        
        # Forward through FC layers
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        
        return x
    
    def get_card_embedding(self, card_id: int) -> torch.Tensor:
        """
        Get the learned embedding for a specific card.
        Useful for visualization and debugging.
        
        Args:
            card_id: Card ID
        
        Returns:
            Embedding vector [embedding_dim]
        """
        card_id_tensor = torch.LongTensor([card_id])
        return self.card_embedding(card_id_tensor).squeeze(0)


class DQNAgent_Embeddings:
    """
    DQN Agent using card embeddings.
    Similar to standard DQN agent but handles the new input format.
    """
    
    def __init__(
        self,
        num_cards: int,
        numeric_state_dim: int,
        num_card_positions: int,
        action_size: int,
        device: torch.device,
        card_embedding_dim: int = 32,
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
    ):
        self.device = device
        self.action_size = action_size
        self.gamma = gamma
        
        # Policy and target networks
        self.policy_net = DQN_Embeddings(
            num_cards=num_cards,
            card_embedding_dim=card_embedding_dim,
            numeric_state_dim=numeric_state_dim,
            num_card_positions=num_card_positions,
            action_size=action_size,
        ).to(device)
        
        self.target_net = DQN_Embeddings(
            num_cards=num_cards,
            card_embedding_dim=card_embedding_dim,
            numeric_state_dim=numeric_state_dim,
            num_card_positions=num_card_positions,
            action_size=action_size,
        ).to(device)
        
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.criterion = nn.SmoothL1Loss()
    
    def select_action(
        self,
        numeric_state: np.ndarray,
        card_ids: np.ndarray,
        legal_actions: List[int],
        epsilon: float,
    ) -> int:
        """
        Select action using epsilon-greedy with action masking.
        
        Args:
            numeric_state: Numeric features [numeric_state_dim]
            card_ids: Card IDs [num_card_positions]
            legal_actions: List of legal action indices
            epsilon: Exploration rate
        
        Returns:
            Selected action index
        """
        if not legal_actions:
            return 0
        
        # Exploration
        if np.random.random() < epsilon:
            return np.random.choice(legal_actions)
        
        # Exploitation
        with torch.no_grad():
            numeric_tensor = torch.as_tensor(numeric_state, dtype=torch.float32, device=self.device).unsqueeze(0)
            card_ids_tensor = torch.as_tensor(card_ids, dtype=torch.long, device=self.device).unsqueeze(0)
            
            q_values = self.policy_net(numeric_tensor, card_ids_tensor).cpu().numpy()[0]
            
            # Mask illegal actions
            masked_q = np.full(self.action_size, -np.inf)
            masked_q[legal_actions] = q_values[legal_actions]
            
            return int(np.argmax(masked_q))
    
    def train_step(self, batch: List[Tuple]) -> float:
        """
        Perform one training step on a batch of experiences.
        
        Args:
            batch: List of (numeric_state, card_ids, action, reward, 
                          next_numeric_state, next_card_ids, done, next_legal) tuples
        
        Returns:
            Loss value
        """
        if len(batch) == 0:
            return 0.0
        
        # Unpack batch
        numeric_states, card_ids, actions, rewards, next_numeric_states, next_card_ids, dones, next_legal_list = zip(*batch)
        
        # Convert to tensors
        numeric_states = torch.as_tensor(np.array(numeric_states), dtype=torch.float32, device=self.device)
        card_ids = torch.as_tensor(np.array(card_ids), dtype=torch.long, device=self.device)
        actions = torch.as_tensor(np.array(actions), dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(np.array(rewards), dtype=torch.float32, device=self.device).unsqueeze(1)
        next_numeric_states = torch.as_tensor(np.array(next_numeric_states), dtype=torch.float32, device=self.device)
        next_card_ids = torch.as_tensor(np.array(next_card_ids), dtype=torch.long, device=self.device)
        dones = torch.as_tensor(np.array(dones), dtype=torch.float32, device=self.device).unsqueeze(1)
        
        # Current Q-values
        current_q_values = self.policy_net(numeric_states, card_ids).gather(1, actions)
        
        # Next Q-values with action masking
        with torch.no_grad():
            next_q_values_all = self.target_net(next_numeric_states, next_card_ids)
            next_q_values = torch.zeros(len(batch), device=self.device)
            
            for i, legal_actions in enumerate(next_legal_list):
                if legal_actions:
                    legal_q = next_q_values_all[i, legal_actions]
                    next_q_values[i] = torch.max(legal_q)
        
        next_q_values = next_q_values.unsqueeze(1)
        
        # Target Q-values (Bellman equation)
        expected_q_values = rewards + (self.gamma * next_q_values * (1 - dones))
        
        # Compute loss
        loss = self.criterion(current_q_values, expected_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """Copy weights from policy network to target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())


def visualize_embeddings(model: DQN_Embeddings, card_database: dict, output_file: str = "embeddings.png"):
    """
    Visualize learned card embeddings using t-SNE or PCA.
    
    Args:
        model: Trained DQN model
        card_database: Dict mapping card_id → card info
        output_file: Where to save visualization
    """
    try:
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
        
        # Get all card embeddings
        card_ids = list(card_database.keys())
        embeddings = []
        
        for cid in card_ids:
            if cid > 0:  # Skip empty (0)
                emb = model.get_card_embedding(cid).detach().cpu().numpy()
                embeddings.append(emb)
        
        embeddings = np.array(embeddings)
        
        # Reduce to 2D with t-SNE
        tsne = TSNE(n_components=2, random_state=42)
        embeddings_2d = tsne.fit_transform(embeddings)
        
        # Plot
        plt.figure(figsize=(12, 8))
        plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.5)
        
        # Label some points
        for i, cid in enumerate([c for c in card_ids if c > 0]):
            if i % 5 == 0:  # Label every 5th card to avoid clutter
                card_name = card_database[cid].get("name", f"Card_{cid}")
                plt.annotate(card_name, (embeddings_2d[i, 0], embeddings_2d[i, 1]))
        
        plt.title("Learned Card Embeddings (t-SNE)")
        plt.xlabel("Dimension 1")
        plt.ylabel("Dimension 2")
        plt.tight_layout()
        plt.savefig(output_file, dpi=150)
        print(f"✅ Embeddings visualization saved to {output_file}")
        
    except ImportError:
        print("⚠️  sklearn not installed. Cannot visualize embeddings.")


if __name__ == "__main__":
    # Test the architecture
    print("Testing DQN with Embeddings...")
    
    device = torch.device("cpu")
    model = DQN_Embeddings(
        num_cards=200,
        card_embedding_dim=32,
        numeric_state_dim=50,
        num_card_positions=20,
        action_size=85,
    ).to(device)
    
    # Test forward pass
    batch_size = 4
    numeric_state = torch.randn(batch_size, 50)
    card_ids = torch.randint(0, 200, (batch_size, 20))
    
    q_values = model(numeric_state, card_ids)
    
    print(f"\n✅ Model architecture:")
    print(f"   Input: numeric_state [{batch_size}, 50] + card_ids [{batch_size}, 20]")
    print(f"   Embeddings: [{batch_size}, 20, 32] → flatten → [{batch_size}, 640]")
    print(f"   Total input: [{batch_size}, 690]")
    print(f"   Output: Q-values [{batch_size}, 85]")
    print(f"\n✅ Forward pass successful!")
    print(f"   Q-values shape: {q_values.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n📊 Model size:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Test embedding lookup
    print(f"\n🎴 Testing card embedding:")
    card_id = 42
    embedding = model.get_card_embedding(card_id)
    print(f"   Card ID {card_id} → Embedding shape: {embedding.shape}")
    print(f"   First 8 values: {embedding[:8].tolist()}")
    
    print("\n🎯 Ready for training!")
