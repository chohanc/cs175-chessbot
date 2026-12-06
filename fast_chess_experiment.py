"""Train the fast evaluator and measure it under a matched chess time control."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import chess
import chess.engine

from fast_chess import ENDGAME_WEIGHTS, FEATURES, FastSearch, TaperedEvaluator, features, material_prior, phase
from material_search_experiment import play_game
from position_benchmark import CONFIRMATION_OPENINGS, OPENINGS
from search_benchmark import STOCKFISH_ELO


SEED = 24
MAX_PLIES = 200
SECONDS = 0.1


def train(dataset, checkpoint, close_positions=False, blend=1.0, prior_checkpoint=None):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    initial_weights = (json.loads(prior_checkpoint.read_text())["weights"]
                       if prior_checkpoint else material_prior())
    raw = json.loads(dataset.read_text())["splits"]
    parts = {}
    for split, rows in raw.items():
        x = torch.zeros((len(rows), FEATURES * 2), dtype=torch.float32)
        y = torch.tensor([row["stockfish_cp"] for row in rows], dtype=torch.float32)
        for index, row in enumerate(rows):
            board = chess.Board(row["fen"])
            mid = phase(board) / 24
            sign = 1 if board.turn else -1
            for feature, count in features(board):
                x[index, feature] += mid * sign * count
                x[index, FEATURES + feature] += (1 - mid) * sign * count
        parts[split] = (x, (y / 450).tanh())

    prior = torch.tensor(initial_weights, dtype=torch.float32).flatten() / 100

    def error(weights, split, close=False):
        x, y = parts[split]
        if close:
            close_mask = y.abs() <= 0.65
            x, y = x[close_mask], y[close_mask]
        return ((x @ weights / 4.5).tanh() - y).abs().mean().item()

    best_weights = prior
    best_error = error(prior, "validation", close_positions)
    best_setting = None
    history = []
    for regularization in (0.02, 0.10, 0.35):
        rng = torch.Generator().manual_seed(SEED)
        correction = torch.nn.Parameter(torch.zeros_like(prior))
        optimizer = torch.optim.AdamW([correction], lr=0.025)
        x, y = parts["train"]
        for epoch in range(1, 21):
            for batch in torch.randperm(len(x), generator=rng).split(128):
                score = (x[batch] @ (prior + correction) / 4.5).tanh()
                errors = F.smooth_l1_loss(score, y[batch], beta=0.2, reduction="none")
                if close_positions:
                    importance = 1 - 0.65 * y[batch].abs()
                    errors = errors * importance / importance.mean()
                loss = errors.mean()
                loss = loss + regularization * correction.square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch % 4 == 0:
                weights = ((prior + correction.detach()) * 100).round() / 100
                val_error = error(weights, "validation", close_positions)
                history.append({"regularization": regularization, "epoch": epoch,
                                "validation_mae": val_error})
                if val_error < best_error:
                    best_error, best_weights = val_error, weights.clone()
                    best_setting = {"regularization": regularization, "epoch": epoch}

    best_weights = ((prior + blend * (best_weights - prior)) * 100).round() / 100
    report = {
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "selected": best_setting, "training_positions": len(parts["train"][1]),
        "prior": {split: error(prior, split) for split in ("validation", "test")},
        "fitted": {split: error(best_weights, split) for split in ("validation", "test")},
        "history": history,
    }
    if close_positions:
        report["close_position_test"] = {"prior": error(prior, "test", True),
                                         "fitted": error(best_weights, "test", True)}
    if blend != 1.0:
        report["learned_weight_fraction"] = blend
    if prior_checkpoint:
        report["prior_checkpoint_sha256"] = hashlib.sha256(prior_checkpoint.read_bytes()).hexdigest()
    checkpoint.write_text(json.dumps({
        "weights": (best_weights.reshape(2, FEATURES) * 100).round().int().tolist(),
        "training": report,
    }, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "history"}))


class MeasuredSearch(FastSearch):
    def __init__(self, evaluator, seconds, *, avoid_endgame_repetition):
        super().__init__(evaluator, seconds, avoid_endgame_repetition=avoid_endgame_repetition)
        self.depths = []
        self.node_counts = []

    def select_move(self, *args, **kwargs):
        result = super().select_move(*args, **kwargs)
        self.depths.append(self.completed_depth)
        self.node_counts.append(self.nodes)
        return result


def play_pair(task):
    stockfish, opening, weights, seconds, elo, endgame_weights = task
    results = []
    with chess.engine.SimpleEngine.popen_uci(stockfish) as engine:
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo,
                          "Threads": 1, "Hash": 32})
        for color in (chess.WHITE, chess.BLACK):
            marker = object()

            def opponent(board):
                return engine.play(board, chess.engine.Limit(time=seconds), game=marker).move

            player = MeasuredSearch(TaperedEvaluator(weights, endgame_weights=endgame_weights), seconds,
                                    avoid_endgame_repetition=endgame_weights is not None)
            game = play_game(player, opening, color, 0, 0, MAX_PLIES, opponent,
                             claim_draw=False, retain_history=True)
            game["median_search_depth"] = statistics.median(player.depths)
            game["median_nodes"] = statistics.median(player.node_counts)
            results.append(game)
        print(f"{opening}: {' / '.join(game['result'] for game in results)}", file=sys.stderr, flush=True)
        return engine.id["name"], results


def benchmark(checkpoint, stockfish, workers, seconds, elo, confirmation, endgame_weights=None):
    weights = (json.loads(checkpoint.read_text())["weights"] if checkpoint else material_prior())
    openings = CONFIRMATION_OPENINGS if confirmation else OPENINGS
    tasks = [(stockfish.resolve(), opening, weights, seconds, elo, endgame_weights) for opening in openings]
    games = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for engine, pair in executor.map(play_pair, tasks):
            games.extend(pair)
    counts = Counter(game["result"] for game in games)
    summary = {
        "results": dict(counts),
        "score_out_of": len(games), "points": counts["win"] + 0.5 * counts["draw"],
        "median_game_search_depth": statistics.median(g["median_search_depth"] for g in games),
        "mean_seconds_per_bot_move": sum(g["player_search_seconds"] for g in games)
        / sum(g["player_moves"] for g in games),
    }
    print(json.dumps({
        "stockfish": engine, "elo_setting": elo, "seconds_per_move_each": seconds,
        "max_plies": MAX_PLIES, "confirmation": confirmation,
        "endgame_weights": endgame_weights,
        "avoid_endgame_repetition": endgame_weights is not None,
        "checkpoint": str(checkpoint) if checkpoint else "material and position prior",
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None,
        "summary": summary, "games": games,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("train")
    fit.add_argument("dataset", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument("--close-positions", action="store_true")
    fit.add_argument("--blend", type=float, default=1.0)
    fit.add_argument("--prior-checkpoint", type=Path,
                     help="start from these weights instead of the hand-set evaluator")
    run = modes.add_parser("benchmark")
    run.add_argument("stockfish", type=Path)
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--workers", type=int, default=3)
    run.add_argument("--seconds", type=float, default=SECONDS)
    run.add_argument("--elo", type=int, default=STOCKFISH_ELO)
    run.add_argument("--confirmation", action="store_true")
    run.add_argument("--endgames", action="store_true", help="use the playable bot's endgame weights")
    args = parser.parse_args()
    if args.mode == "train":
        if not 0 < args.blend <= 1:
            parser.error("--blend must be greater than zero and at most one")
        train(args.dataset, args.checkpoint, args.close_positions, args.blend, args.prior_checkpoint)
    else:
        if args.workers < 1 or not math.isfinite(args.seconds) or args.seconds <= 0:
            parser.error("workers and seconds must be positive")
        endgame_weights = ENDGAME_WEIGHTS if args.endgames else None
        benchmark(args.checkpoint, args.stockfish, args.workers, args.seconds, args.elo, args.confirmation,
                  endgame_weights)


if __name__ == "__main__":
    main()
