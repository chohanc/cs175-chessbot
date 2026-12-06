"""Play a terminal game against the fast chess bot."""

import argparse
import json
import math
from pathlib import Path

import chess

from fast_chess import ENDGAME_WEIGHTS, FastSearch, TaperedEvaluator
from move_ranker import MoveRanker, MoveScorer


DEFAULT_WEIGHTS = Path(__file__).with_name("fast_blended_evaluator.json")


def show_board(board, color):
    files = range(8) if color == chess.WHITE else range(7, -1, -1)
    ranks = range(7, -1, -1) if color == chess.WHITE else range(8)
    for rank in ranks:
        pieces = [board.piece_at(chess.square(file, rank)) for file in files]
        symbols = " ".join(piece.symbol() if piece else "." for piece in pieces)
        print(f"{rank + 1}  {symbols}")
    print("   " + " ".join(chess.FILE_NAMES[file] for file in files))


def play(bot, color):
    board = chess.Board()
    print(f"You're playing {chess.COLOR_NAMES[color]}. Enter a move such as e4 or e2e4. Use quit to stop.")
    while (outcome := board.outcome()) is None:
        print()
        show_board(board, color)
        if board.turn == color:
            if board.is_check():
                print("You're in check.")
            try:
                command = input("Your move> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if command.lower() in {"quit", "exit", "q"}:
                return
            try:
                move = board.parse_san(command)
                if move not in board.legal_moves:
                    raise ValueError("illegal move")
            except ValueError:
                print("That move isn't legal. Try again.")
                continue
        else:
            legal = [move.uci() for move in board.legal_moves]
            move = chess.Move.from_uci(bot.select_move(board, legal))
            print(f"Bot plays {board.san(move)}")
        board.push(move)

    print()
    show_board(board, color)
    ending = outcome.termination.name.lower().replace("_", " ")
    if outcome.winner is None:
        print(f"Draw by {ending}.")
    else:
        print(f"{chess.COLOR_NAMES[outcome.winner].capitalize()} wins by {ending}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--color", choices=("white", "black"), default="white")
    parser.add_argument("--seconds", type=float, default=0.1, help="bot time budget per move")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--move-ranker", type=Path, help="optional trained root move ranking checkpoint")
    parser.add_argument("--move-scorer", type=Path, help="optional trained root move scoring checkpoint")
    parser.add_argument("--partial-search", action="store_true", help="use verified results from an interrupted depth")
    parser.add_argument("--gui", action="store_true", help="open the graphical board")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    weights = json.loads(args.weights.read_text())["weights"]
    evaluator = TaperedEvaluator(weights, endgame_weights=ENDGAME_WEIGHTS)
    ranker = None
    if args.move_ranker is not None:
        coefficients = json.loads(args.move_ranker.read_text())["coefficients"]
        ranker = MoveRanker(coefficients, evaluator)
    scorer = None
    if args.move_scorer is not None:
        coefficients = json.loads(args.move_scorer.read_text())["coefficients"]
        scorer = MoveScorer(coefficients, evaluator)
    bot = FastSearch(evaluator, args.seconds, move_ranker=ranker, move_scorer=scorer,
                     use_partial_iteration=args.partial_search, avoid_endgame_repetition=True)
    color = args.color == "white"
    if args.gui:
        from board_view import open_board

        open_board(bot, color)
    else:
        play(bot, color)


if __name__ == "__main__":
    main()
