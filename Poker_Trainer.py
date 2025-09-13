import torch
import torch.nn as nn
import torch.nn.functional as F
from Poker_Game import PokerGame
import random
import numpy as np

class PokerTrainer:
    def __init__(self, strategy_net, value_net, learning_rate=1e-4):
        self.strategy_net = strategy_net
        self.value_net = value_net

        self.strategy_optimizer = torch.optim.Adam(
            strategy_net.parameters(), lr=learning_rate
        )

        self.value_optimizer = torch.optim.Adam(
            value_net.parameters(), lr=learning_rate
        )

        self.experience_buffer = []

    def collect_experience(self, num_games=100):
        """Collect experience by playing games"""
        for _ in range(num_games):
            game = PokerGame(num_players=2)
            game_experience = self.play_single_game(game)
            self.experience_buffer.extend(game_experience)

    def play_single_game(self, game):
        """Play a single game and collect experience"""
        game.start_new_hand()
        experience = []

        while not (game.is_hand_complete()):
            current_player_id = game.current_player

            # Get game state
            game_state = game.get_game_state(current_player_id)

            # Get legal actions
            legal_actions = game.get_legal_actions(current_player_id)

            if not legal_actions:
                break

            # Get action from network (with exploration)
            action, bet_amount, action_info = self.strategy_net.get_action(
                {key: value.unsqueeze(0) for key, value in game_state.items() if key != 'legal_actions'},
                legal_actions,
                deterministic=False
            )

            # Store experience
            experience.append({
                'game_state': game_state,
                'action': action,
                'bet_amount': bet_amount,
                'player_id': current_player_id,
                'action_probs': action_info['action_probs'],
                'legal_actions': legal_actions
            })

            # Apply action to game
            game.apply_action(current_player_id, action, bet_amount)

            # Move to next player or next betting round
            if game.is_betting_round_complete():
                if game.betting_round < 4:
                    game.advance_to_next_betting_round()
                else:
                    break
            else:
                # Move to the next active player
                game.current_player = self.get_next_active_player(game)
        
        # Calculate final rewards
        final_rewards = self.calculate_final_rewards(game)

        # Add rewards to experience
        for exp in experience:
            exp['reward'] = final_rewards[exp['player_id']]

        return experience
    
    def get_next_active_player(self, game):
        """Get next active player in turn order"""
        for i in range(1, game.num_players + 1):
            next_player = (game.current_player + i) % game.num_players
            if not game.players[next_player].is_folded:
                return next_player
        return game.current_player
    
    def calculate_final_rewards(self, game):
        """Calculate final rewards for all players"""
        rewards = {i: 0 for i in range(game.num_players)}

        active_players = [p for p in game.players if not p.is_folded]

        if len(active_players) == 1:
            # One player wins the pot
            winner = active_players[0]
            rewards[winner.player_id] = game.pot
        else:
            # Simplified: split pot equally (in real poker, evaluate hands)
            pot_share = game.pot / len(active_players)
            for player in active_players:
                rewards[player.player_id] = pot_share

        # Subtract total bets from rewards
        for player in game.players:
            rewards[player.player_id] -= player.total_bet_this_hand

        return rewards
    
    def train_networks(self, batch_size=32, num_epochs=10):
        """Train both strategy and value networks"""
        if len(self.experience_buffer) < batch_size:
            return
        
        for epoch in range(num_epochs):
            # sample batch
            batch = random.sample(self.experience_buffer, batch_size)

            # Train strategy network
            self.train_strategy_network(batch)

            # Train value network
            self.train_value_network(batch)

    def train_strategy_network(self, batch):
        """Train strategy network using policy gradient"""
        self.strategy_optimizer.zero_grad()

        total_loss = 0

        for experience in batch:
            # Prepare game state
            game_state = {}
            for key, value in experience['game_state'].items():
                if (key != 'legal_actions'):
                    game_state[key] = value.unsqueeze(0)

            # Get network output
            action_probs, bet_size_probs = self.strategy_net(game_state)

            # Calculate policy gradient loss
            action_idx = experience['action'].value
            action_prob = action_probs[0, action_idx]

            # Simple REINFORCE loss
            reward = experience['reward']
            loss = -torch.log(action_prob + 1e-8) * reward

            total_loss += loss

        # Average loss and backpropogate
        avg_loss = total_loss / len(batch)
        avg_loss.backward()
        self.strategy_optimizer.step()

    def train_value_network(self, batch):
        """Train value network"""
        self.value_optimizer.zero_grad()

        total_loss = 0

        for experience in batch:
            # Prepare game state
            game_state = {}
            for key, value in experience['game_state'].items():
                if (key != 'legal_actions'):
                    game_state[key] = value.unsqueeze(0)

            # Get value prediction
            predicted_value = self.value_net(game_state)

            # Calculate MSE loss with actual reward
            target_value = torch.tensor([experience['reward']], dtype=torch.float32)
            loss = F.mse_loss(predicted_value, target_value)

            total_loss += loss
        
        # Average loss and backpropogate
        avg_loss = total_loss / len(batch)
        avg_loss.backward()
        self.value_optimizer.step()

    def train(self, num_iterations=1000):
        """"Main training loop"""
        for iteration in range(num_iterations):
            # Collect experience
            self.collect_experience(num_games=50)

            # Train networks
            self.train_networks()

            # Clear old experience (to prevent overfitting)
            if (len(self.experience_buffer) > 10000):
                self.experience_buffer = self.experience_buffer[-5000:]

            # Print progress
            if (iteration % 100) == 0:
                avg_reward = np.mean([exp['reward'] for exp in self.experience_buffer[-1000:]])
                print(f"Iteration {iteration}, Average Reward: {avg_reward:.2f}")
