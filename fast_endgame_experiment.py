"""Tune two simple king-and-piece endgame weights on CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import statistics
import sys

import chess
import chess.engine

from fast_chess import ENDGAME_WEIGHTS, FastSearch, TaperedEvaluator
from play import DEFAULT_WEIGHTS


WEIGHT_OPTIONS = ((0, 0), (16, 12), (30, 20), (48, 24))
DEFENDER_NODES = 2_000
MAX_PLIES = 80


def starting_positions(seed, per_piece, seen):
    randomizer = random.Random(seed)
    for piece in (chess.QUEEN, chess.ROOK):
        for index in range(per_piece):
            color = index % 2 == 0
            while True:
                own, enemy, extra = randomizer.sample(chess.SQUARES, 3)
                board = chess.Board(None)
                board.set_piece_at(own, chess.Piece(chess.KING, color))
                board.set_piece_at(enemy, chess.Piece(chess.KING, not color))
                board.set_piece_at(extra, chess.Piece(piece, color))
                board.turn = color
                key = board.board_fen()
                if board.is_valid() and key not in seen:
                    seen.add(key)
                    yield chess.piece_name(piece), board.fen()
                    break


def play_batch(task):
    stockfish, weights, conversion_weights, seconds, positions, avoid_repetition = task
    evaluator = TaperedEvaluator(weights, endgame_weights=conversion_weights if any(conversion_weights) else None)
    search = FastSearch(evaluator, seconds, avoid_endgame_repetition=avoid_repetition)
    rows = []
    with chess.engine.SimpleEngine.popen_uci(stockfish) as opponent:
        opponent.configure({"Threads": 1, "Hash": 16})
        for piece, fen in positions:
            board = chess.Board(fen)
            stronger = board.turn
            marker = object()
            outcome = board.outcome()
            while outcome is None and board.ply() < (0 if stronger else 1) + MAX_PLIES:
                if board.turn == stronger:
                    legal = [move.uci() for move in board.legal_moves]
                    board.push_uci(search.select_move(board, legal))
                else:
                    board.push(opponent.play(board, chess.engine.Limit(nodes=DEFENDER_NODES), game=marker).move)
                outcome = board.outcome(claim_draw=board.turn != stronger)
            result = "mate" if outcome and outcome.winner == stronger else "draw" if outcome else "cap"
            rows.append({"piece": piece, "fen": fen, "result": result,
                         "termination": outcome.termination.name if outcome else "ply_cap",
                         "moves": (board.ply() + stronger) // 2})
    return rows


def measure(pool, stockfish, weights, conversion_weights, seconds, positions, avoid_repetition=False):
    tasks = [(stockfish, weights, conversion_weights, seconds, positions[index:index + 3], avoid_repetition)
             for index in range(0, len(positions), 3)]
    games = [row for batch in pool.map(play_batch, tasks) for row in batch]
    mates = sum(row["result"] == "mate" for row in games)
    score = statistics.mean(row["moves"] if row["result"] == "mate" else MAX_PLIES / 2 for row in games)
    print(f"{conversion_weights} at {seconds}s, avoid repetitions = {avoid_repetition}: "
          f"{mates}/{len(games)} mates, {score:.1f} mean capped moves", file=sys.stderr, flush=True)
    return {"weights": conversion_weights, "seconds": seconds, "avoid_repetition": avoid_repetition,
            "mates": mates, "mean_capped_moves": score, "games": games}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stockfish", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--confirmation", action="store_true", help="test the chosen weights on a fresh seed")
    mode.add_argument("--repetition", action="store_true", help="compare the draw rule on a third set")
    mode.add_argument("--final-check", action="store_true", help="test the playable configuration on 80 new positions")
    args = parser.parse_args()
    weights = json.loads(args.checkpoint.read_text())["weights"]
    stockfish = args.stockfish.resolve()
    seen = set()
    practice = list(starting_positions(17524, 8, seen))
    held_out = list(starting_positions(240175, 16, seen))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.final_check:
            list(starting_positions(517024, 24, seen))
            list(starting_positions(651725, 16, seen))
            held_out = list(starting_positions(177560, 40, seen))
            training = []
            selected = ENDGAME_WEIGHTS
            test = [measure(pool, stockfish, weights, selected, 0.1, held_out, avoid_repetition=True)]
        elif args.repetition:
            list(starting_positions(517024, 24, seen))
            held_out = list(starting_positions(651725, 16, seen))
            training = []
            selected = ENDGAME_WEIGHTS
            test = [measure(pool, stockfish, weights, option, 0.1, held_out, avoid_repetition)
                    for option in ((0, 0), selected) for avoid_repetition in (False, True)]
        elif args.confirmation:
            held_out = list(starting_positions(517024, 24, seen))
            training = []
            selected = ENDGAME_WEIGHTS
            test = [measure(pool, stockfish, weights, option, 0.1, held_out) for option in ((0, 0), selected)]
        else:
            training = [measure(pool, stockfish, weights, option, 0.03, practice) for option in WEIGHT_OPTIONS]
            winner = max(training, key=lambda result: (result["mates"], -result["mean_capped_moves"]))
            selected = winner["weights"]
            test = [measure(pool, stockfish, weights, option, 0.1, held_out)
                    for option in dict.fromkeys(((0, 0), selected))]
    print(json.dumps({"selected_weights": selected, "defender_nodes": DEFENDER_NODES,
                      "defender_can_claim_draw": True, "ply_cap": MAX_PLIES,
                      "train": training, "test": test}, indent=2))


if __name__ == "__main__":
    main()
