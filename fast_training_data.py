"""Add Stockfish-scored positions from short, seeded self-play games."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

import chess
import chess.engine

from position_evaluator import relative_fen
from position_training import SELFPLAY_OPENINGS


LABEL_NODES = 16_000
PLAY_NODES = 5_000


def collect_game(stockfish, opening, index):
    board = chess.Board()
    for san in opening.split():
        board.push_san(san)
    randomizer = random.Random(17524 + index)
    marker = object()
    rows = []
    with chess.engine.SimpleEngine.popen_uci(stockfish) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        while board.ply() < 132 and not board.is_game_over(claim_draw=True):
            ply = board.ply()
            if ply < 12:
                options = engine.analyse(board, chess.engine.Limit(nodes=PLAY_NODES),
                                         multipv=3, game=marker)
                best = options[0]["score"].relative.score(mate_score=10_000)
                choices = [row["pv"][0] for row in options
                           if row["score"].relative.score(mate_score=10_000) >= best - 70]
                move = randomizer.choice(choices)
            elif ply % 3 == index % 3:
                info = engine.analyse(board, chess.engine.Limit(nodes=LABEL_NODES), game=marker)
                cp = info["score"].relative.score(mate_score=10_000)
                rows.append({"game": f"fast_stockfish_selfplay/{index}", "fen": board.fen(),
                             "stockfish_cp": cp})
                move = info["pv"][0]
            else:
                move = engine.play(board, chess.engine.Limit(nodes=PLAY_NODES), game=marker).move
            board.push(move)
    return rows


def collect(source, output, stockfish, games, workers):
    dataset = json.loads(source.read_text())
    seen = {" ".join(relative_fen(chess.Board(row["fen"])).split()[:4])
            for rows in dataset["splits"].values() for row in rows}
    new_positions = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(collect_game, stockfish, SELFPLAY_OPENINGS[index % len(SELFPLAY_OPENINGS)], index)
                for index in range(games)]
        for index, job in enumerate(jobs, 1):
            for row in job.result():
                key = " ".join(relative_fen(chess.Board(row["fen"])).split()[:4])
                if key not in seen:
                    seen.add(key)
                    new_positions.append(row)
            print(f"Game {index}/{games}: {len(new_positions)} new positions", file=sys.stderr, flush=True)
    dataset["splits"]["train"].extend(new_positions)
    dataset["extra_selfplay"] = {"games": games, "positions": len(new_positions), "nodes": LABEL_NODES}
    output.write_text(json.dumps(dataset, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("stockfish", type=Path)
    parser.add_argument("--games", type=int, default=54)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.games < 1 or args.workers < 1:
        parser.error("games and workers must be positive")
    collect(args.source, args.output, args.stockfish.resolve(), args.games, args.workers)


if __name__ == "__main__":
    main()
