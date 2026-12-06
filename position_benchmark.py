"""Play paired openings with the learned evaluator and the existing baselines."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import chess
import torch

from position_evaluator import PositionNetwork, PositionSearchPlayer
from search_benchmark import (
    DEPTH, MATERIAL_WEIGHT, MAX_PLIES, STOCKFISH_ELO, STOCKFISH_SECONDS,
    MaterialSearchPlayer, game_pairs, load_player, stockfish_pairs,
)


OPENINGS = (
    "d4 d6 c4 Nf6",
    "g3 d5 Bg2 Nf6",
    "e4 b6 d4 Bb7",
    "c4 c5 Nc3 Nc6",
    "b4 e5 Bb2 Bxb4",
    "f4 d5 Nf3 Nf6",
)
CONFIRMATION_OPENINGS = (
    "d4 b6 c4 Bb7",
    "e4 a6 d4 b5",
    "e4 h6 d4 d5",
    "c4 g6 Nc3 Bg7",
    "Nf3 c5 c4 Nc6",
    "e3 e5 d4 Nc6",
)


def load_kind(kind, base, learned):
    if kind == "material":
        return MaterialSearchPlayer(device="cpu", material_weight=MATERIAL_WEIGHT)
    if kind == "dqn":
        return load_player(torch.load(base, map_location="cpu", weights_only=True), MATERIAL_WEIGHT)
    model = PositionNetwork()
    model.load_state_dict(torch.load(learned, map_location="cpu", weights_only=True)["model"])
    return PositionSearchPlayer(model)


def run_match(task):
    player_kind, opponent_kind, base, learned, stockfish, openings, retain_history = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    player = load_kind(player_kind, base, learned)
    label = f"{player_kind} vs {opponent_kind}"
    if retain_history is not None:
        player.search_claim_draw = False
        label += " | move history" if retain_history else " | board snapshot"
    if opponent_kind == "stockfish":
        engine, games = stockfish_pairs(player, stockfish, openings, label)
        return {"player": player_kind, "opponent": engine, "games": games}

    challenger = load_kind(opponent_kind, base, learned)

    def opponent(board):
        legal = [move.uci() for move in board.legal_moves]
        move = challenger.search_move(board.fen(), legal, DEPTH)
        return chess.Move.from_uci(move)

    return {"player": player_kind, "opponent": opponent_kind, "retain_history": retain_history,
            "games": game_pairs(player, openings, opponent, label, retain_history=bool(retain_history))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dqn", type=Path)
    parser.add_argument("learned", type=Path)
    parser.add_argument("stockfish", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--mode", choices=("stockfish", "head-to-head", "all"), default="all")
    parser.add_argument("--confirmation", action="store_true",
                        help="use a second set of six held-out openings")
    parser.add_argument("--repetition-comparison", action="store_true",
                        help="compare search with and without move history across both opening sets")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    matches = []
    if args.mode != "head-to-head":
        matches.extend((kind, "stockfish") for kind in ("material", "dqn", "learned"))
    if args.mode != "stockfish":
        matches.extend(("learned", kind) for kind in ("material", "dqn"))
    if args.repetition_comparison and (args.mode != "head-to-head" or args.confirmation):
        parser.error("--repetition-comparison requires --mode head-to-head and uses both opening sets")
    if args.repetition_comparison:
        openings = OPENINGS + CONFIRMATION_OPENINGS
        history_settings = (False, True)
    else:
        openings = CONFIRMATION_OPENINGS if args.confirmation else OPENINGS
        history_settings = (None,)
    tasks = [(player, opponent, args.dqn, args.learned, args.stockfish.resolve(), openings, history)
             for history in history_settings for player, opponent in matches]
    report = {
        "search_depth": DEPTH, "max_plies": MAX_PLIES, "claim_draw": False,
        "stockfish_elo": STOCKFISH_ELO, "stockfish_seconds_per_move": STOCKFISH_SECONDS,
        "dqn_sha256": hashlib.sha256(args.dqn.read_bytes()).hexdigest(),
        "learned_sha256": hashlib.sha256(args.learned.read_bytes()).hexdigest(),
        "learned_checkpoint": str(args.learned),
        "openings": openings,
    }
    if args.repetition_comparison:
        report["learned_search_claim_draw"] = False
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        report["batches"] = list(executor.map(run_match, tasks))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
