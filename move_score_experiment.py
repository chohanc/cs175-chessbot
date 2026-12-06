"""Learn score corrections from tactical 5-second searches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import chess
import chess.engine

from fast_chess import MATE, FastSearch, TaperedEvaluator, position_key
from move_ranker import MoveScorer, move_features
from move_ranker_experiment import TEST_TURNS, choose, compare_searches, distinct_positions, replay, stockfish_score
from play import DEFAULT_WEIGHTS


TURNS = (4, 6, 8, 10, 13, 16, 20, 25, 30)
FAST_SECONDS = 0.1
TEACHER_SECONDS = 5.0


def configure(engine):
    engine.configure({"Threads": 1, "Hash": 16})


def screen(task):
    stockfish, weights, histories = task
    fast = FastSearch(TaperedEvaluator(weights), FAST_SECONDS)
    examples = []
    with chess.engine.SimpleEngine.popen_uci(stockfish) as engine:
        configure(engine)
        for moves in histories:
            board = replay(moves)
            played, _ = choose(board, fast)
            reference = engine.analyse(board, chess.engine.Limit(nodes=8_000), game=object())
            reference_move = reference["pv"][0].uci()
            best = reference["score"].pov(board.turn).score(mate_score=10_000)
            if played != reference_move and abs(best) < 600:
                loss = best - stockfish_score(engine, board, played, 8_000)
                if loss >= 75:
                    examples.append({"moves": moves, "fast_move": played,
                                     "reference_move": reference_move, "screen_loss_cp": loss})
    return examples


def label(task):
    stockfish, weights, examples = task
    teacher = FastSearch(TaperedEvaluator(weights), TEACHER_SECONDS)
    with chess.engine.SimpleEngine.popen_uci(stockfish) as engine:
        configure(engine)
        for row in examples:
            board = replay(row["moves"])
            move, depth = choose(board, teacher)
            candidates = dict.fromkeys((row["fast_move"], move, row["reference_move"]))
            row["teacher_move"] = move
            row["teacher_depth"] = depth
            row["scores_cp"] = {uci: stockfish_score(engine, board, uci, 32_000)
                                for uci in candidates}
    return examples


def run_jobs(action, positions, stockfish, weights, workers, chunk):
    tasks = [(stockfish, weights, positions[start:start + chunk])
             for start in range(0, len(positions), chunk)]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, batch in enumerate(pool.map(action, tasks), 1):
            results.extend(batch)
            print(f"{action.__name__} {index}/{len(tasks)} batches", file=sys.stderr, flush=True)
    return results


def collect(stockfish, logs, checkpoint, weights, workers, limit):
    seen = set()
    histories = [moves for log in logs for moves in distinct_positions(log, TURNS, seen)]
    rows = run_jobs(screen, histories, stockfish, weights, workers, 24)
    rows.sort(key=lambda row: row["screen_loss_cp"], reverse=True)
    examples = run_jobs(label, rows[:limit], stockfish, weights, workers, 3)
    checkpoint.write_text(json.dumps({"searched_positions": len(histories),
                                      "screened_blunders": len(rows),
                                      "seconds": TEACHER_SECONDS,
                                      "game_logs": [log.name for log in logs],
                                      "examples": examples}, indent=2) + "\n")
    print(f"Labeled {len(examples)} of {len(rows)} tactical candidates from {len(histories)} positions")


def tactical_pairs(examples):
    for row in examples:
        played = row["fast_move"]
        scores = row["scores_cp"]
        teacher = row["teacher_move"]
        gain = scores[teacher] - scores[played]
        if gain >= 50:
            yield row["moves"], played, teacher, gain, 2.0
        else:
            # Use the Stockfish move when the deeper search still misses the tactic.
            reference = row["reference_move"]
            gain = scores[reference] - scores[played]
            if gain >= 50:
                yield row["moves"], played, reference, gain, 1.0


def pairs_from_earlier_run(rows):
    for row in rows:
        if row["baseline_move"] != row["teacher_move"]:
            yield row["moves"], row["baseline_move"], row["teacher_move"], row["teacher_gain_cp"], 0.5


def shallow_scores(board, moves, search):
    for depth in (3, 2):
        scores = []
        for move in moves:
            search.select_move(board, [move], search_depth=depth)
            if search.completed_depth != depth or abs(search.completed_score) >= MATE - 100:
                break
            scores.append(search.completed_score)
        if len(scores) == len(moves):
            return scores
    return None


def train(data, previous, checkpoint, weights):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(1)
    dataset = json.loads(data.read_text())
    examples = dataset["examples"]
    older = json.loads(previous.read_text())["labels"] if previous else []
    pairs = list(tactical_pairs(examples)) + list(pairs_from_earlier_run(older))
    evaluator = TaperedEvaluator(weights)
    search = FastSearch(evaluator, 0.35)
    inputs, targets, importance = [], [], []
    for history, first, second, gain, weight in pairs:
        board = replay(history)
        scores = shallow_scores(board, (first, second), search)
        if scores is None:
            continue
        moves = (chess.Move.from_uci(first), chess.Move.from_uci(second))
        features = list(move_features(board, moves, evaluator, include_replies=True))
        inputs.append(torch.tensor(features[1]) - torch.tensor(features[0]))
        residual = gain - (scores[1] - scores[0])
        targets.append(max(-150, min(150, residual)) / 100)
        importance.append(weight)
    if not inputs:
        raise ValueError("No scored move pairs were available for training")
    x, y, weight = torch.stack(inputs), torch.tensor(targets), torch.tensor(importance)
    model = torch.nn.Parameter(torch.zeros(x.shape[-1]))
    optimizer = torch.optim.Adam([model], lr=0.025)
    for _ in range(120):
        error = F.smooth_l1_loss(x @ model, y, beta=0.3, reduction="none")
        loss = (error * weight).sum() / weight.sum() + 0.08 * model.square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    report = {"seconds": dataset["seconds"], "searched_positions": dataset["searched_positions"],
              "game_logs": dataset["game_logs"], "tactical_positions": len(examples),
              "five_second_improvements_50cp": sum(
                  row["scores_cp"][row["teacher_move"]] - row["scores_cp"][row["fast_move"]] >= 50
                  for row in examples),
              "pairs_used": len(inputs), "previous_label_file": previous.name if previous else None}
    checkpoint.write_text(json.dumps({"coefficients": (100 * model.detach()).tolist(),
                                      "training": report, "examples": examples,
                                      "earlier_positions": [row["moves"] for row in older]}, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def compare(stockfish, logs, checkpoint, weights, partial_search):
    model = json.loads(checkpoint.read_text())
    train_positions = [row["moves"] for row in model["examples"]] + model["earlier_positions"]
    seen = {position_key(replay(moves)) for moves in train_positions}
    histories = (moves for log in logs for moves in distinct_positions(log, TEST_TURNS, seen))
    evaluator = TaperedEvaluator(weights)
    baseline = FastSearch(evaluator, FAST_SECONDS)
    scorer = None if partial_search else MoveScorer(model["coefficients"], evaluator)
    candidate = FastSearch(evaluator, FAST_SECONDS, move_scorer=scorer,
                           use_partial_iteration=partial_search)
    report = compare_searches(stockfish, histories, baseline, candidate)
    variant = "partial_search" if partial_search else "learned_scorer"
    print(json.dumps({"variant": variant, "game_logs": [log.name for log in logs], **report}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    label_positions = modes.add_parser("collect")
    check = modes.add_parser("compare")
    for mode in (label_positions, check):
        mode.add_argument("stockfish", type=Path)
        mode.add_argument("checkpoint", type=Path)
        mode.add_argument("logs", type=Path, nargs="+")
    label_positions.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    label_positions.add_argument("--limit", type=int, default=36)
    check.add_argument("--partial-search", action="store_true")
    fit = modes.add_parser("train")
    fit.add_argument("dataset", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument("--previous", type=Path)
    args = parser.parse_args()
    weights = json.loads(DEFAULT_WEIGHTS.read_text())["weights"]
    if args.mode == "collect":
        if args.limit < 1:
            parser.error("limit must be positive")
        collect(args.stockfish.resolve(), args.logs, args.checkpoint, weights, args.workers, args.limit)
    elif args.mode == "train":
        train(args.dataset, args.previous, args.checkpoint, weights)
    else:
        compare(args.stockfish.resolve(), args.logs, args.checkpoint, weights, args.partial_search)


if __name__ == "__main__":
    main()
