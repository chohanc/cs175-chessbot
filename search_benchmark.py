"""Benchmark trained chess search against fresh networks, material search, or Stockfish."""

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
from player import MATE_SCORE, SelfLearningPlayer, material_score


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
FINE_TUNING_OPENINGS = ("e4 Nf6 e5 Nd5", "e4 Nc6 d4 d5", "d4 c5 d5 Nf6", "b3 e5 Bb2 Nc6")
DEPTH = 2
MAX_PLIES = 120
MATERIAL_WEIGHT = 0.1
SEEDS = (24, 25, 26)
STOCKFISH_ELO = 1320
STOCKFISH_SECONDS = 0.1


def game_pairs(player, openings, opponent, label, *, retain_history=False):
    games = []
    for opening in openings:
        for color in (chess.WHITE, chess.BLACK):
            game = play_game(player, opening, color, 0, DEPTH, MAX_PLIES, opponent,
                             claim_draw=False, retain_history=retain_history)
            games.append(game)
            print(f"{label} | {opening} | {game['bot_color']} | "
                  f"{game['result']} | {game['plies']} plies", file=sys.stderr, flush=True)
    return games


def stockfish_pairs(player, stockfish_path, openings, label):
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

        games = game_pairs(player, openings, opponent, label)
        return engine.id["name"], games


def load_player(checkpoint, material_weight, quiescence_plies=0):
    player = SelfLearningPlayer(model=build_model(**checkpoint["model_config"]), device="cpu",
                                material_weight=material_weight, quiescence_plies=quiescence_plies)
    player.model.load_state_dict(checkpoint["model"])
    player.model.eval()
    return player


class MaterialSearchPlayer(SelfLearningPlayer):
    """Use the same alpha-beta search with a material-only leaf score."""

    def evaluate_position(self, board):
        if board.is_checkmate():
            return -MATE_SCORE
        if board.is_game_over(claim_draw=True):
            return 0.0
        return self.material_weight * material_score(board)


def run_material_only(task):
    checkpoint_path, openings = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    trained = load_player(checkpoint, MATERIAL_WEIGHT)
    material = MaterialSearchPlayer(device="cpu", material_weight=MATERIAL_WEIGHT)

    def opponent(board):
        legal = [move.uci() for move in board.legal_moves]
        move = material.search_move(board.fen(), legal, DEPTH)
        return chess.Move.from_uci(move)

    return {"games": game_pairs(trained, openings, opponent, "vs material-only search")}


def run_batch(task):
    checkpoint_path, seed, stockfish_path, material_weight, quiescence_plies, openings = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    configuration = checkpoint["model_config"]
    trained = load_player(checkpoint, material_weight, quiescence_plies)
    if stockfish_path is None:
        torch.manual_seed(seed)
        fresh = SelfLearningPlayer(model=build_model(**configuration), device="cpu",
                                   material_weight=material_weight)
        fresh.model.eval()

        def opponent(board):
            legal = [move.uci() for move in board.legal_moves]
            move = fresh.select_move(board.fen(), legal, training=False, search_depth=DEPTH)
            return chess.Move.from_uci(move)

        return {"seed": seed, "games": game_pairs(trained, openings, opponent, f"seed {seed}")}

    label = f"{checkpoint_path.name} | material {material_weight:g} | quiescence {quiescence_plies}"
    stockfish, games = stockfish_pairs(trained, stockfish_path, openings, label)
    return {"checkpoint": checkpoint_path.name,
            "material_weight": material_weight, "quiescence_plies": quiescence_plies,
            "stockfish": stockfish, "games": games}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    opponent = parser.add_mutually_exclusive_group()
    opponent.add_argument("--stockfish", type=Path)
    opponent.add_argument("--material-only", action="store_true")
    parser.add_argument("--challenger", type=Path,
                        help="compare a second checkpoint against Stockfish on held-out openings")
    parser.add_argument("--quiescence", type=int, default=0,
                        help="compare material-aware search with and without this many tactical plies")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.quiescence < 0 or (args.quiescence and args.stockfish is None):
        parser.error("--quiescence requires a nonnegative count and a Stockfish path when enabled")
    if args.challenger is not None and (args.stockfish is None or args.quiescence):
        parser.error("--challenger requires --stockfish and depth-2 search without quiescence")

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
    runner = run_batch
    if args.material_only:
        report.update(material_weight=MATERIAL_WEIGHT, opponent="material-only alpha-beta")
        chunk_size = (len(OPENINGS) + args.workers - 1) // args.workers
        tasks = [(args.checkpoint, OPENINGS[start:start + chunk_size])
                 for start in range(0, len(OPENINGS), chunk_size)]
        runner = run_material_only
    elif args.stockfish is None:
        report["material_weight"] = MATERIAL_WEIGHT
        tasks = [(args.checkpoint, seed, None, MATERIAL_WEIGHT, 0, OPENINGS) for seed in SEEDS]
    else:
        report.update(stockfish_elo=STOCKFISH_ELO, stockfish_seconds_per_move=STOCKFISH_SECONDS)
        if args.challenger is not None:
            report["challenger_sha256"] = hashlib.sha256(args.challenger.read_bytes()).hexdigest()
            tasks = [(path, None, args.stockfish.resolve(), MATERIAL_WEIGHT, 0, FINE_TUNING_OPENINGS)
                     for path in (args.checkpoint, args.challenger)]
        else:
            settings = ((MATERIAL_WEIGHT, 0), (MATERIAL_WEIGHT, args.quiescence)) if args.quiescence else (
                (0.0, 0), (MATERIAL_WEIGHT, 0))
            tasks = [(args.checkpoint, None, args.stockfish.resolve(), weight, extension, STOCKFISH_OPENINGS)
                     for weight, extension in settings]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        report["batches"] = list(executor.map(runner, tasks))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
