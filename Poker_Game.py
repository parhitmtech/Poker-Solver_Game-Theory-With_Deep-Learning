import torch
from Game_data_structures import Action, Card, Deck, Player
from typing import List, Dict
import numpy as np

class PokerGame:
    def __init__(self, num_players: int = 2, small_blind: int = 5, big_blind: int = 10):
        self.num_players = num_players
        self.small_blind = small_blind
        self.big_blind = big_blind

        # Initialize players
        self.players = [Player(i) for i in range(num_players)]

        # Game state
        self.deck = Deck()
        self.community_cards = [] # the 5 cards that are opened on the table 
        self.pot = 0
        self.current_player = 0
        self.dealer_position = 0 # the one who distributes the cards to the players and puts the community cards
        self.betting_round = 0 # 0=preflop, 1=flop, 2=turn, 3=river
        self.current_bet = 0
        self.last_raise_amount = 0

        #Track betting action
        self.betting_history = []
        self.players_acted = set()

    def start_new_hand(self):
        """Initialize a new hand"""
        # Reset the players
        for player in self.players:
            player.reset_for_new_hand()

        # Reset game state
        self.deck = Deck()
        self.community_cards = []
        self.pot = 0
        self.betting_round = 0
        self.current_bet = self.big_blind
        self.betting_history = []
        self.players_acted = set()

        # Post blinds
        self.post_blinds()

        # Deal hole cards
        self.deal_hole_cards()

        # Set first player to act (after big blind)
        self.current_player = (self.dealer_position + 3) % self.num_players

    def post_blinds(self):
        """Post small and big blinds"""
        sb_pos = (self.dealer_position + 1) % self.num_players
        bb_pos = (self.dealer_position + 2) % self.num_players

        # Small blind
        sb_amount = min(self.small_blind, self.players[sb_pos].stack)
        self.players[sb_pos].current_bet = sb_amount
        self.players[sb_pos].stack -= sb_amount
        self.pot += sb_amount

        # Big blind
        bb_amount = min(self.big_blind, self.players[sb_pos].stack)
        self.players[bb_pos].current_bet = bb_amount
        self.players[bb_pos].stack -= bb_amount
        self.pot += bb_amount

        # Record blinds in betting history
        self.betting_history.append({
            'player': sb_pos,
            'action': Action.RAISE,
            'amount': sb_amount,
            'betting_round': 0
        })
        self.betting_history.append({
            'player': bb_pos,
            'action': Action.RAISE,
            'amount': bb_amount,
            'betting_round': 0 
        })

    def deal_hole_cards(self):
        """Deal 2 hole cards to each player"""
        for _ in range(2):
            for player in self.players:
                if not player.is_folded:
                    player.hole_cards.append(self.deck.deal_card())

    def get_legal_actions(self, player_id: int) -> List[Action]:
        """Get legal actions for a player"""
        player = self.players[player_id]
        legal_actions = []

        if player.is_folded:
            return []
        
        # Can always fold (unless already all-in)
        if not player.is_all_in:
            legal_actions.append(Action.FOLD)

        # Can call if there's a bet to call and player has chips
        call_amount = self.current_bet - player.current_bet
        if (call_amount > 0) and (player.stack > 0):
            legal_actions.append(Action.CALL)
        elif (call_amount == 0):
            legal_actions.append(Action.CALL) # We'll treat check as call with 0

        # Can raise if player has enough chips and hasn't exceeded raise limit 
        min_raise = self.current_bet + self.last_raise_amount
        if player.stack + player.current_bet >= min_raise:
            legal_actions.append(Action.RAISE)

        return legal_actions
    
    def apply_action(self, player_id: int, action: Action, raise_amount: int = 0):
        """Apply player's action to the game state"""
        player = self.players[player_id]    

        if (action == Action.FOLD):
            player.is_folded = True

        elif (action == Action.CALL):
            call_amount = min(self.current_bet - player.current_bet, player.stack)
            player.stack -= call_amount
            player.current_bet += call_amount
            self.pot += call_amount

            if (player.stack == 0):
                player.is_all_in = True

        elif (action == Action.RAISE):
            # First call the current bet
            call_amount = min(self.current_bet - player.current_bet, player.stack)
            player.stack -= call_amount
            player.current_bet += call_amount
            self.pot += call_amount

            # Then raise
            actual_raise = min(raise_amount, player.stack)
            player.stack -= actual_raise
            player.current_bet += actual_raise
            self.pot += actual_raise

            # Update the game state
            self.last_raise_amount = actual_raise
            self.current_bet = player.current_bet

            if player.stack == 0:
                player.is_all_in = True
            
        # Record action in betting history
        self.betting_history.append({
            'player': player_id,
            'action': action, 
            'amount': player.current_bet,
            'betting_round': self.betting_round,
        })

        # Mark player as having acted
        self.players_acted.add(player_id)

    def is_betting_round_complete(self) -> bool:
        """Check if current betting round is complete"""
        active_players = [p for p in self.players if not p.is_folded]

        # If only one player left, betting is complete
        if (len(active_players) <= 1):
            return True
        
        # Check if all active players have acted and matched the current bet
        for player in active_players:
            if (player.player_id not in self.players_acted):
                return False
            if (player.current_bet != self.current_bet) and (not player.is_all_in):
                return False
            
        return True
    
    def advance_to_next_betting_round(self):
        """Move to next betting round (flop, turn, river)"""
        # Reset betting state
        for player in self.players:
            player.current_bet = 0
        self.current_bet = 0 # game state
        self.last_raise_amount = self.big_blind
        self.players_acted = set()

        # Deal community cards
        if self.betting_round == 0:  # Deal flop
            for _ in range(3):
                self.community_cards.append(self.deck.deal_card())
        elif self.betting_round in [1, 2]: # Deal turn or river
            self.community_cards.append(self.deck.deal_card())

        self.betting_round += 1

        # Set first player to act (first active player after dealer)
        for i in range(1, self.num_players + 1):
            player_pos = (self.dealer_position + i) % self.num_players
            if not self.players[player_pos].is_folded:
                self.current_player = player_pos
                break
    
    def is_hand_complete(self) -> bool:
        """Check if the hand is complete"""
        active_players = [p for p in self.players if not p.is_folded]

        # Hand is complete if only one player remains or we've completed river betting
        return (len(active_players) <= 1) or (self.betting_round >= 4 and self.is_betting_round_complete())
    
    def get_game_state(self, player_id: int) -> Dict:
        """Get the game state from a specific player's perspective"""
        player = self.players[player_id]

        # Convert hole cards to vectors 
        hole_cards_vector = np.zeros(52)
        for card in player.hole_cards:
            hole_cards_vector += card.to_vector()

        # Convert community cards to vectors
        community_cards_vector = np.zeros(52)
        for card in self.community_cards:
            community_cards_vector += card.to_vector()

        # Betting history features
        betting_features = self.get_betting_features()

        # Position and pot features
        position_features = np.zeros(self.num_players)
        position_features[player_id] = 1

        pot_features = np.array([
            self.pot / 1000.0, # normalize pot size
            player.stack / 1000.0, # normalize stack size
            self.current_bet / 100.0, # normalize current bet
            len(self.community_cards) / 5.0, # Betting round progress
        ])

        return {
            'hole_cards': torch.FloatTensor(hole_cards_vector),
            'community_cards': torch.FloatTensor(community_cards_vector),
            'betting_history': torch.FloatTensor(betting_features),
            'position': torch.LongTensor([player_id]),      
            'pot_stack_info': torch.FloatTensor(pot_features),
            'legal_actions': self.get_legal_actions(player_id)
        }
    
    def get_betting_features(self) -> np.ndarray:
        """Extract features from betting history"""
        # Create a fixed_size feature vector from betting history
        features = np.zeros(100) # Fixed size for neural network

        for i, action_data in enumerate(self.betting_history[-20:]): # Last 20 actions
            if i < 20: 
                base_idx = i * 5
                features[base_idx] = action_data['player']
                features[base_idx + 1] = action_data['action'].value
                features[base_idx + 2] = action_data['amount'] / 100.0 # Normalized
                features[base_idx + 3] = action_data['betting_round']
                features[base_idx + 4] = 1.0 # action occurred

        return features