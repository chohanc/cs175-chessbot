"""
command example:
python train.py --games 100
python train.py --checkpoint cnn_c32_b3.pt --games 100
"""

"""Train a shared DQN chess player through self-play."""
from collections import Counter

from chess_env import ChessEnv
from model_builder import build_player, checkpoint_path, model_variant, parse_args


def main():
    args, model = parse_args(training=True)
    player = build_player(args, model)
    filename = checkpoint_path(args, model_variant(model))

    if filename.is_file() and filename.stat().st_size > 0:
        player.load(filename)
        for group in player.optimizer.param_groups:
            group["lr"] = args.lr
        print(f"Resuming training from {filename}")
    else:
        filename.parent.mkdir(parents=True, exist_ok=True)
        print(f"Starting a new training run. Checkpoint: {filename}")

    env = ChessEnv()
    results = Counter()
    print(f"Model: {model_variant(model)}")
    print(f"Device: {player.device}")
    print(f"Training games: {args.games}")
    print(f"Learning rate: {args.lr}")
    print(f"Batch size: {args.batch_size}")
    print(f"Search depth: {args.search_depth}")
    print(f"Previously trained games: {player.games_trained}")
    print(f"Previous training steps: {player.training_steps}")

    for game in range(1, args.games + 1):
        state = env.reset()
        losses = []

        for ply in range(1, args.max_plies + 1):
            legal_moves = env.get_legal_moves()
            action = player.select_move(
                state, legal_moves, training=True, search_depth=args.search_depth
            )
            next_state, reward, done = env.step(action)
            capped = ply == args.max_plies and not done
            if capped:
                reward = 0.0

            player.remember(state, action, reward, next_state, done or capped)
            loss = player.train_step()
            if loss is not None:
                losses.append(loss)

            if done or capped:
                result = env.get_result() if done else "capped"
                break
            state = next_state

        player.finish_episode()
        results[result] += 1
        loss_text = f"{sum(losses) / len(losses):.5f}" if losses else "warming up"
        print(
            f"Game {game}/{args.games} | total_games={player.games_trained} | "
            f"result={result} | plies={ply} | "
            f"epsilon={player.epsilon:.3f} | loss={loss_text} | "
            f"results={dict(results)}"
        )
        if game % args.save_every == 0 or game == args.games:
            player.save(filename)

    print(f"Total games trained: {player.games_trained}")
    print(f"Total training steps: {player.training_steps}")
    print(f"Saved trained network to {filename}")


if __name__ == "__main__":
    main()
