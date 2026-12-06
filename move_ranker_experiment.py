"""Learn root move ordering from 1-second searches and test it at 100 ms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import statistics
import sys
import time

import chess
import chess.engine

from fast_chess import FastSearch, TaperedEvaluator, position_key
from move_ranker import MoveRanker, move_features
from play import DEFAULT_WEIGHTS


FAST_SECONDS = 0.1
TEACHER_SECONDS = 1.0
TRAIN_TURNS = (3, 5, 7, 9, 12, 15, 18, 21, 25, 29)
TEST_TURNS = (4, 8, 13, 19)


def replay(moves):
    board = chess.Board()
    for move in moves:
        board.push_uci(move)
    return board


def positions(log, turns):
    for game in json.loads(log.read_text())["games"]:
        board = chess.Board()
        bot_color = game["bot_color"] == "white"
        bot_turn = 0
        for uci in game["moves_uci"].split():
            if board.turn == bot_color:
                bot_turn += 1
                if bot_turn in turns and board.legal_moves.count() > 1:
                    yield [move.uci() for move in board.move_stack]
            board.push_uci(uci)


def distinct_positions(log, turns, seen):
    for moves in positions(log, turns):
        key = position_key(replay(moves))
        if key not in seen:
            seen.add(key)
            yield moves


def choose(board, search):
    legal = [move.uci() for move in board.legal_moves]
    return search.select_move(board, legal), search.completed_depth


def stockfish_score(engine, board, uci, nodes):
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes), game=object(),
                          root_moves=[chess.Move.from_uci(uci)])
    return info["score"].pov(board.turn).score(mate_score=10_000)


def label_chunk(task):
    stockfish, weights, positions = task
    evaluator = TaperedEvaluator(weights)
    teacher = FastSearch(evaluator, TEACHER_SECONDS)
    baseline = FastSearch(evaluator, FAST_SECONDS)
    rows = []
    with chess.engine.SimpleEngine.popen_uci(stockfish) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for moves in positions:
            board = replay(moves)
            slow, slow_depth = choose(board, teacher)
            fast, fast_depth = choose(board, baseline)
            gain = 0
            if slow != fast:
                gain = (stockfish_score(engine, board, slow, 12_000)
                        - stockfish_score(engine, board, fast, 12_000))
            rows.append({"moves": moves, "teacher_move": slow, "baseline_move": fast,
                         "teacher_depth": slow_depth, "baseline_depth": fast_depth,
                         "teacher_gain_cp": gain})
    return rows


def fit(rows, evaluator):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(1)
    inputs, targets, importance = [], [], []
    for row in rows:
        gain = row["teacher_gain_cp"]
        if gain < -35:
            continue
        board = replay(row["moves"])
        legal = list(board.legal_moves)
        inputs.append(torch.tensor(list(move_features(board, legal, evaluator))))
        targets.append(legal.index(chess.Move.from_uci(row["teacher_move"])))
        importance.append(2.0 if gain >= 50 else 1.0)

    x = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)
    mask = torch.arange(x.shape[1]) < torch.tensor([len(row) for row in inputs])[:, None]
    y = torch.tensor(targets)
    weight = torch.tensor(importance)
    model = torch.nn.Parameter(torch.zeros(x.shape[-1]))
    optimizer = torch.optim.Adam([model], lr=0.035)
    for _ in range(100):
        logits = (x @ model).masked_fill(~mask, float("-inf"))
        loss = (F.cross_entropy(logits, y, reduction="none") * weight).mean()
        loss = loss + 0.06 * model.square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.detach().tolist(), len(inputs)


def train(stockfish, log, checkpoint, weights, workers):
    histories = list(distinct_positions(log, TRAIN_TURNS, set()))
    chunks = [histories[start:start + 8] for start in range(0, len(histories), 8)]
    jobs = [(stockfish, weights, chunk) for chunk in chunks]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(label_chunk, jobs):
            rows.extend(batch)
            print(f"Labeled {len(rows)}/{len(histories)} positions", file=sys.stderr, flush=True)
    coefficients, used = fit(rows, TaperedEvaluator(weights))
    report = {"teacher_seconds": TEACHER_SECONDS, "baseline_seconds": FAST_SECONDS,
              "game_log": log.name, "labeled": len(rows), "used": used,
              "teacher_improvements_50cp": sum(row["teacher_gain_cp"] >= 50 for row in rows)}
    checkpoint.write_text(json.dumps({"coefficients": coefficients, "training": report,
                                      "labels": rows}, indent=2) + "\n")
    print(json.dumps(report))


def compare_searches(stockfish, histories, baseline, trained):
    rows = []
    elapsed = {baseline: [], trained: []}
    with chess.engine.SimpleEngine.popen_uci(stockfish) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for moves in histories:
            board = replay(moves)
            # Alternate the execution order to spread timing effects across both players.
            players = (baseline, trained) if len(rows) % 2 == 0 else (trained, baseline)
            results = {}
            for player in players:
                start = time.perf_counter()
                results[player] = choose(board, player)
                elapsed[player].append(time.perf_counter() - start)
            fast, fast_depth = results[baseline]
            candidate, trained_depth = results[trained]
            scores = {move: stockfish_score(engine, board, move, 24_000)
                      for move in dict.fromkeys((fast, candidate))}
            rows.append({"moves": moves, "baseline_move": fast, "ranked_move": candidate,
                         "baseline_depth": fast_depth, "ranked_depth": trained_depth,
                         "baseline_cp": scores[fast], "ranked_cp": scores[candidate]})
        engine_name = engine.id["name"]
    changes = [row["ranked_cp"] - row["baseline_cp"] for row in rows]
    return {
        "stockfish": engine_name,
        "seconds": FAST_SECONDS,
        "positions": len(rows),
        "changed_moves": sum(row["baseline_move"] != row["ranked_move"] for row in rows),
        "better_by_50cp": sum(change >= 50 for change in changes),
        "worse_by_50cp": sum(change <= -50 for change in changes),
        "mean_change_cp_capped_at_300": statistics.mean(max(-300, min(300, c)) for c in changes),
        "median_baseline_depth": statistics.median(row["baseline_depth"] for row in rows),
        "median_ranked_depth": statistics.median(row["ranked_depth"] for row in rows),
        "mean_baseline_ms": round(statistics.mean(elapsed[baseline]) * 1000, 1),
        "mean_ranked_ms": round(statistics.mean(elapsed[trained]) * 1000, 1),
        "results": rows,
    }


def compare(stockfish, log, checkpoint, weights):
    model = json.loads(checkpoint.read_text())
    seen = {position_key(replay(row["moves"])) for row in model["labels"]}
    evaluator = TaperedEvaluator(weights)
    baseline = FastSearch(evaluator, FAST_SECONDS)
    ranked = FastSearch(evaluator, FAST_SECONDS,
                        move_ranker=MoveRanker(model["coefficients"], evaluator))
    histories = distinct_positions(log, TEST_TURNS, seen)
    report = compare_searches(stockfish, histories, baseline, ranked)
    print(json.dumps({"game_log": log.name, **report}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "compare"))
    parser.add_argument("stockfish", type=Path)
    parser.add_argument("game_log", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    weights = json.loads(DEFAULT_WEIGHTS.read_text())["weights"]
    if args.mode == "train":
        train(args.stockfish.resolve(), args.game_log, args.checkpoint, weights, args.workers)
    else:
        compare(args.stockfish.resolve(), args.game_log, args.checkpoint, weights)


if __name__ == "__main__":
    main()
