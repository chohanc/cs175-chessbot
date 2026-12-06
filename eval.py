"""
cmd example:
    python eval.py --checkpoint cnn_c32_b3.pt --search-depth 3 --games 10
"""

"""Evaluate a saved chess DQN against Stockfish."""
import csv
import shutil

import chess.engine

from game_runner import GameRunner
from model_builder import build_player, checkpoint_path, model_variant, parse_args
from player_stockfish import StockfishPlayer
from pathlib import Path
from tempfile import NamedTemporaryFile


class EvaluationPlayer:
    """Bind the DQN's evaluation settings to GameRunner's player interface."""

    def __init__(self, player, name, search_depth):
        self.player = player
        self.name = name
        self.search_depth = search_depth

    def select_move(self, state, legal_moves):
        return self.player.select_move(
            state, legal_moves, training=False, search_depth=self.search_depth
        )


class Eval:
    def __init__(self, player1, player2, *, checkpoint = None):
        self.bot = player1
        self.opponent = player2
        self.checkpoint = checkpoint

    def run_games(self, num_games):
        if num_games < 1:
            raise ValueError("num_games must be at least 1")

        wins = draws = losses = 0
        total_seconds = 0.0
        total_plies = 0

        for i in range(num_games):
            bot_color = "white" if i % 2 == 0 else "black"
            game = GameRunner(self.bot, self.opponent, bot_color)
            result = game.run_game()

            winner_color = game.env.get_winner()
            if winner_color is None:
                draws += 1
                outcome = "DRAW"
            elif winner_color == bot_color:
                wins += 1
                outcome = "WIN"
            else:
                losses += 1
                outcome = "LOSS"

            played = i + 1
            print(
                f"[Eval {played}/{num_games}] {bot_color} {outcome} | "
                f"{result['num_plies']} plies | {result['duration']:.2f}s | "
                f"W/D/L {wins}/{draws}/{losses} | win rate {wins / played:.1%}",
                flush=True,
            )
            total_seconds += result["duration"]
            total_plies += result["num_plies"]

        trained_player = (
            self.bot.player if isinstance(self.bot, EvaluationPlayer) else self.bot
        )

        stats = {
            "bot": self.bot.name,
            "opponent": self.opponent.name,
            "games": num_games,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate_pct": round(100 * wins / num_games, 2),
            "avg_game_seconds": round(total_seconds / num_games, 2),
            "avg_plies": round(total_plies / num_games, 2),
            "games_trained": getattr(trained_player, "games_trained", None),
            "training_steps": getattr(trained_player, "training_steps", None),
            "score_pct": round(100 * (wins + 0.5 * draws) / num_games, 2),
            "search_depth": getattr(self.bot, "search_depth", None),
            "checkpoint": self.checkpoint,
        }
        self.record_stats(stats)
        return stats

    def record_stats(self, stats):
        with open("eval_summary.csv", "a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=stats.keys())
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(stats)


def main():
    args, model = parse_args(training=False)
    variant = model_variant(model)
    filename = checkpoint_path(args, variant)
    if not filename.is_file():
        raise SystemExit(f"Checkpoint not found: {filename}")

    stockfish_path = shutil.which("stockfish")
    if stockfish_path is None:
        raise SystemExit("Stockfish executable not found on PATH.")

    player = build_player(args, model)
    player.load(filename)
    player.model.eval()
    player.material_weight = args.material_weight
    if args.material_weight:
        variant = f"{variant}_material{args.material_weight:g}"
    bot = EvaluationPlayer(player, variant, args.search_depth)

    with chess.engine.SimpleEngine.popen_uci(stockfish_path) as engine:
        min_elo = engine.options["UCI_Elo"].min
        engine.quit()

    opponent = StockfishPlayer(stockfish_path, elo=min_elo)
    try:
        opponent.name = f"stockfish_elo{min_elo}"
        print(f"{bot.name} (depth {args.search_depth}) vs {opponent.name}")
        print(f"Checkpoint {filename} | trained games {player.games_trained}")
        print(Eval(bot, opponent, checkpoint=str(filename)).run_games(args.games))
    finally:
        opponent.close()


if __name__ == "__main__":
    main()
