import torch
import torch.nn as nn
import torch.nn.functional as F
from Game_data_structures import Action, Card, Deck, Player

class PokerStrategyNetwork(nn.Module):
    def __init__(self, hidden_size=512, num_players=2, enable_cfr=False):
        super().__init__()

        # Input dimensions 
        self.hole_cards_dim = 52
        self.community_cards_dim = 52
        self.betting_history_dim = 100
        self.position_dim = num_players
        self.pot_stack_dim = 4

        # Input processing layers
        self.hole_cards_encoder = nn.Sequential(
            nn.Linear(self.hole_cards_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.community_cards_encoder = nn.Sequential(
            nn.Linear(self.community_cards_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.betting_history_encoder = nn.Sequential(
            nn.Linear(self.betting_history_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.position_encoder = nn.Embedding(num_players, 32)

        # Main strategy network
        total_input_dim = 64 + 64 + 128 + 32 + self.pot_stack_dim

        self.main_network = nn.Sequential(
            nn.Linear(total_input_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU()
        )

        # Output heads
        self.action_head = nn.Linear(hidden_size // 2, 3) # [fold, call, raise]
        self.bet_size_head = nn.Linear(hidden_size // 2, 10) # 10 different bet sizes

        # CFR-specific outputs
        self.enable_cfr = enable_cfr
        if (enable_cfr):
            self.regret_head = nn.Linear(hidden_size // 2, 3) # For CFR regrets
            self.cumulative_strategy_head = nn.Linear(hidden_size // 2, 3)

    def forward(self, game_state):
        # Process each input component\
        hole_features = self.hole_cards_encoder(game_state['hole_cards'])
        community_features = self.community_cards_encoder(game_state['community_cards'])
        betting_features = self.betting_history_encoder(game_state['betting_history'])
        position_features = self.position_encoder(game_state['position']).squeeze(1)
        pot_features = game_state['pot_stack_info']

        # Concatenate all features
        combined_features = torch.cat([
            hole_features, community_features, betting_features, 
            position_features, pot_features
        ], dim=-1)

        # Main network forward pass
        main_output = self.main_network(combined_features)

        # Get action probabilities and bet sizes
        action_logits = self.action_head(main_output)
        bet_size_logits = self.bet_size_head(main_output)

        # Apply softmax 
        action_probs = F.softmax(action_logits, dim=-1)
        bet_size_probs = F.softmax(bet_size_logits, dim=-1)

        return action_probs, bet_size_probs
    
    def get_action(self, game_state, legal_actions, deterministic=False):
        """Get action from the network, respecting legal actions"""
        action_probs, bet_size_probs = self.forward(game_state)

        # mask illegal actions
        action_mask = torch.zeros_like(action_probs) 
        for action in legal_actions:
            action_mask[:, action.value] = 1 # setting illegal actions to 0

        # Apply mask and normalize
        masked_probs = action_probs * action_mask 
        masked_probs = masked_probs / (masked_probs.sum(dim=-1, keepdim=True) + 1e-8)

        if deterministic:
            action_idx = torch.argmax(masked_probs, dim=-1)
        else:
            action_idx = torch.multinomial(masked_probs, 1).squeeze(-1)

        # Convert back to Action enum
        action = Action(action_idx.item())

        # Get bet size if raising 
        if action == Action.RAISE:
            if deterministic:
                bet_size_idx = torch.argmax(bet_size_probs, dim=-1)
            else:
                bet_size_idx = torch.multinomial(bet_size_probs, 1).squeeze(-1)

            # Convert bet size index to actual amount
            bet_sizes = [10, 20, 30, 50, 75, 100, 150, 200, 300, 500] # Predefined sizes
            bet_amount = bet_sizes[bet_size_idx.item()]
        else:
            bet_amount = 0

        return action, bet_amount, {
            'action_probs': masked_probs,
            'bet_size_probs': bet_size_probs
        }