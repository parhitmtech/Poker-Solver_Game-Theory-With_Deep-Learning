import torch
from Poker_Strategy_Network import PokerStrategyNetwork
from Poker_Value_Network import PokerValueNetwork
from Poker_Trainer import PokerTrainer
from Poker_Game import PokerGame

# Initialize networks
strategy_net = PokerStrategyNetwork(hidden_size=512, num_players=2)
value_net = PokerValueNetwork(hidden_size=512, num_players=2)

# Initialize trainer
trainer = PokerTrainer(strategy_net, value_net, learning_rate=1e-4)

# Start training
print("Starting basic poker training...")
trainer.train(num_iterations=1000)

# Test the trained agent
def test_agent():
    game = PokerGame(num_players=2)
    game.start_new_hand()

    print("Testing trained agent...")

    while not game.is_hand_complete():
        current_player_id = game.current_player
        game_state = game.get_game_state(current_player_id)
        legal_actions = game.get_legal_actions(current_player_id)

        if not legal_actions:
            break

        # Get action from trained network
        action, bet_amount, _ = strategy_net.get_action(
            {key: value.unsqueeze(0) for key, value in game_state.items() if key != 'legal_actions'},
            legal_actions,
            deterministic=True
        )

        print(f"Player {current_player_id}: {action} (amount: {bet_amount})")

        game.apply_action(current_player_id, action, bet_amount)

        if game.is_betting_round_complete():
            if (game.betting_round < 4):
                game.advance_to_next_betting_round()
            else:
                break
        else:
            game.current_player = trainer.get_next_active_player(game)

# Run test
test_agent()