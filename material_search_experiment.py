"""Compare DQN and material-aware search with the same trained checkpoint."""

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import chess
import torch

from model_builder import build_model
from player import MATE_SCORE, SelfLearningPlayer, material_score


OPENINGS = ("e4 e5", "d4 d5", "c4 e5", "Nf3 d5")
EARLY_PLIES = 12


def material_move(board, rng):
    """Pick a mate or the best immediate material balance, with seeded ties."""
    mover = board.turn
    best_score = -math.inf
    best_moves = []
    for move in list(board.legal_moves):
        board.push(move)
        outcome = board.outcome(claim_draw=True)
        score = -material_score(board)
        if outcome is not None:
            score = MATE_SCORE if outcome.winner == mover else 0
        board.pop()
        if score > best_score:
            best_score = score
            best_moves = [move]
        elif score == best_score:
            best_moves.append(move)
    return rng.choice(best_moves)


def play_game(player, opening, bot_color, seed, depth, max_plies, opponent=None,
              *, claim_draw=True, retain_history=False):
    board = chess.Board()
    for san in opening.split():
        board.push_san(san)
    rng = random.Random(seed)
    early_queen_capture = None
    outcome = None
    player_moves = 0
    player_seconds = 0.0
    start = time.perf_counter()
    while board.ply() < max_plies and outcome is None:
        if board.turn == bot_color:
            legal = [move.uci() for move in board.legal_moves]
            position = board if retain_history else board.fen()
            move_start = time.perf_counter()
            uci = player.select_move(position, legal, training=False, search_depth=depth)
            player_seconds += time.perf_counter() - move_start
            player_moves += 1
            move = chess.Move.from_uci(uci)
        else:
            move = opponent(board) if opponent is not None else material_move(board, rng)
            if (board.ply() < EARLY_PLIES and early_queen_capture is None
                    and board.piece_at(move.to_square) == chess.Piece(chess.QUEEN, bot_color)):
                early_queen_capture = {"ply": board.ply() + 1, "before": board.fen(),
                                       "move": move.uci()}
        board.push(move)
        outcome = board.outcome(claim_draw=claim_draw)
    if outcome is None:
        result = "capped"
    elif outcome.winner is None:
        result = "draw"
    else:
        result = "win" if outcome.winner == bot_color else "loss"
    balance = material_score(board)
    return {
        "opening": opening, "bot_color": chess.COLOR_NAMES[bot_color], "opponent_seed": seed,
        "result": result, "plies": board.ply(), "seconds": round(time.perf_counter() - start, 2),
        "player_search_seconds": round(player_seconds, 3), "player_moves": player_moves,
        "termination": outcome.termination.name.lower() if outcome else "ply_cap",
        "final_material_pawns": balance if board.turn == bot_color else -balance,
        "early_queen_capture": early_queen_capture,
        "moves_uci": " ".join(move.uci() for move in board.move_stack),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-plies", type=int, default=120)
    parser.add_argument("--material-weight", type=float, default=0.1)
    args = parser.parse_args()
    if args.depth < 1 or args.max_plies <= 2:
        parser.error("depth must be positive and max plies must exceed the two opening plies")
    if not math.isfinite(args.material_weight) or args.material_weight <= 0:
        parser.error("material weight must be finite and positive")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    player = SelfLearningPlayer(model=build_model(**checkpoint["model_config"]), device="cpu")
    player.model.load_state_dict(checkpoint["model"])
    player.model.eval()

    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    report = {
        "python": platform.python_version(), "torch": str(torch.__version__), "chess": chess.__version__,
        "checkpoint": args.checkpoint.name, "checkpoint_sha256": checkpoint_hash,
        "games_trained": checkpoint["games_trained"], "training_steps": checkpoint["training_steps"],
        "search_depth": args.depth, "max_plies": args.max_plies, "early_queen_capture_through_ply": EARLY_PLIES,
        "opponent": "greedy material with mate detection and seeded ties", "variants": {},
    }
    for name, weight in (("dqn", 0.0), ("dqn_plus_material", args.material_weight)):
        player.material_weight = weight
        games = []
        for index, opening in enumerate(OPENINGS):
            for color in (chess.WHITE, chess.BLACK):
                game = play_game(player, opening, color, 2 * index + int(color),
                                 args.depth, args.max_plies)
                games.append(game)
                print(f"{name} | {opening} | {game['bot_color']} | "
                      f"{game['result']} | {game['plies']} plies", file=sys.stderr, flush=True)
        report["variants"][name] = {
            "material_weight": weight,
            "results": {result: sum(game["result"] == result for game in games)
                        for result in ("win", "draw", "loss", "capped")},
            "early_queen_captures": sum(game["early_queen_capture"] is not None for game in games),
            "mean_final_material_pawns": statistics.mean(game["final_material_pawns"] for game in games),
            "games": games,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
