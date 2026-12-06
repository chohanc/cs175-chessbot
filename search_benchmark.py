"""Compare trained and untrained search, or compare leaf scores against Stockfish."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import chess
import chess.engine
import torch

from material_search_experiment import EARLY_PLIES, play_game
from model_builder import build_model
from player import SelfLearningPlayer


OPENINGS = (
    "e4 e5 Nf3 Nc6",
    "e4 c5 Nf3 d6",
    "e4 e6 d4 d5",
    "e4 c6 d4 d5",
    "e4 d5 exd5 Qxd5",
    "d4 d5 c4 e6",
    "d4 Nf6 c4 g6",
    "d4 f5 Nf3 Nf6",
    "c4 e5 Nc3 Nf6",
    "Nf3 d5 g3 c5",
)
STOCKFISH_OPENINGS = (OPENINGS[0], OPENINGS[1], OPENINGS[5], OPENINGS[6])
DEPTH = 2
MAX_PLIES = 120
MATERIAL_WEIGHT = 0.1
SEEDS = (24, 25, 26)
STOCKFISH_ELO = 1320
STOCKFISH_SECONDS = 0.1


def game_pairs(player, openings, opponent, label):
    games = []
    for opening in openings:
        for color in (chess.WHITE, chess.BLACK):
            game = play_game(player, opening, color, 0, DEPTH, MAX_PLIES, opponent,
                             claim_draw=False)
            games.append(game)
            print(f"{label} | {opening} | {game['bot_color']} | "
                  f"{game['result']} | {game['plies']} plies", file=sys.stderr, flush=True)
    return games


def run_batch(task):
    checkpoint_path, seed, stockfish_path, material_weight = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    configuration = checkpoint["model_config"]
    trained = SelfLearningPlayer(model=build_model(**configuration), device="cpu",
                                 material_weight=material_weight)
    trained.model.load_state_dict(checkpoint["model"])
    trained.model.eval()
    if stockfish_path is None:
        torch.manual_seed(seed)
        fresh = SelfLearningPlayer(model=build_model(**configuration), device="cpu",
                                   material_weight=material_weight)
        fresh.model.eval()

        def opponent(board):
            legal = [move.uci() for move in board.legal_moves]
            move = fresh.select_move(board.fen(), legal, training=False, search_depth=DEPTH)
            return chess.Move.from_uci(move)

        return {"seed": seed, "games": game_pairs(trained, OPENINGS, opponent, f"seed {seed}")}

    with chess.engine.SimpleEngine.popen_uci(stockfish_path) as engine:
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": STOCKFISH_ELO,
                          "Threads": 1, "Hash": 32})
        game_marker = None

        def opponent(board):
            nonlocal game_marker
            if board.ply() <= 5:
                game_marker = object()
            return engine.play(board, chess.engine.Limit(time=STOCKFISH_SECONDS),
                               game=game_marker).move

        games = game_pairs(trained, STOCKFISH_OPENINGS, opponent, f"material {material_weight:g}")
        return {"material_weight": material_weight, "stockfish": engine.id["name"], "games": games}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--stockfish", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    report = {
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "games_trained": checkpoint["games_trained"],
        "training_steps": checkpoint["training_steps"],
        "search_depth": DEPTH,
        "max_plies": MAX_PLIES,
        "claim_draw": False,
        "early_queen_capture_through_ply": EARLY_PLIES,
    }
    if args.stockfish is None:
        report["material_weight"] = MATERIAL_WEIGHT
        tasks = [(args.checkpoint, seed, None, MATERIAL_WEIGHT) for seed in SEEDS]
    else:
        report.update(stockfish_elo=STOCKFISH_ELO, stockfish_seconds_per_move=STOCKFISH_SECONDS)
        tasks = [(args.checkpoint, None, args.stockfish.resolve(), weight)
                 for weight in (0.0, MATERIAL_WEIGHT)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        report["batches"] = list(executor.map(run_batch, tasks))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
