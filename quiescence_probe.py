"""Replay positions immediately before the first three-point material deficit."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import chess
import chess.engine
import torch

from player import material_score
from search_benchmark import DEPTH, MATERIAL_WEIGHT, load_player


def replay_positions(games):
    for game in games:
        board = chess.Board()
        for san in game["opening"].split():
            board.push_san(san)
        before = None
        played = None
        bot_color = game["bot_color"] == "white"
        for uci in game["moves_uci"].split()[4:]:
            move = chess.Move.from_uci(uci)
            if board.turn == bot_color:
                before, played = board.copy(), move
            board.push(move)
            if before is not None and board.turn == bot_color and material_score(board) <= -3:
                yield game, before, played, board.ply()
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("stockfish", type=Path)
    parser.add_argument("--games", type=Path, default=Path("search_vs_stockfish18.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    player = load_player(checkpoint, MATERIAL_WEIGHT)
    source = json.loads(args.games.read_text())
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if source["checkpoint_sha256"] != checkpoint_hash:
        parser.error("checkpoint differs from the source games")
    baseline = next(batch for batch in source["batches"] if batch["material_weight"] == MATERIAL_WEIGHT)
    nodes = 25_000
    results = []
    with chess.engine.SimpleEngine.popen_uci(args.stockfish.resolve()) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        for game, board, played, deficit_ply in replay_positions(baseline["games"]):
            legal = [move.uci() for move in board.legal_moves]
            choices = []
            scores = {}
            for extension in (0, 2):
                player.quiescence_plies = extension
                start = time.perf_counter()
                move = chess.Move.from_uci(player.select_move(
                    board.fen(), legal, training=False, search_depth=DEPTH))
                seconds = time.perf_counter() - start
                if move not in scores:
                    info = engine.analyse(board, chess.engine.Limit(nodes=nodes),
                                          root_moves=[move], game=object())
                    scores[move] = info["score"].pov(board.turn).score(mate_score=10_000)
                choices.append({"quiescence_plies": extension, "move": move.uci(),
                                "san": board.san(move), "stockfish_cp": scores[move],
                                "move_seconds": round(seconds, 4)})
            if choices[0]["move"] != played.uci():
                raise RuntimeError(f"baseline move did not reproduce for {board.fen()}")
            results.append({
                "opening": game["opening"], "bot_color": game["bot_color"],
                "moves_to_position": " ".join(move.uci() for move in board.move_stack),
                "fen": board.fen(), "deficit_ply": deficit_ply, "choices": choices,
            })
        print(json.dumps({"checkpoint_sha256": checkpoint_hash, "source": args.games.name,
                          "search_depth": DEPTH, "material_weight": MATERIAL_WEIGHT,
                          "stockfish": engine.id["name"], "nodes_per_move": nodes,
                          "results": results}, indent=2))


if __name__ == "__main__":
    main()
