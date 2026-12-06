"""Fine-tune the position evaluator on pairs of Stockfish continuations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import chess
import chess.engine
import torch
from torch.nn import functional as F

from position_evaluator import PositionNetwork, relative_fen
from position_training import SEED, metrics, tensors


NODES = 25_000
LIMITS = {"train": 360, "validation": 120, "test": 150}


def label_pairs(stockfish, rows):
    pairs = []
    with chess.engine.SimpleEngine.popen_uci(stockfish.resolve()) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        for row in rows:
            board = chess.Board(row["fen"])
            choices = engine.analyse(board, chess.engine.Limit(nodes=NODES), multipv=3, game=object())
            if len(choices) < 2:
                continue
            best, worse = choices[0], choices[-1]
            pair = []
            for choice in (best, worse):
                pv = choice.get("pv", [])
                if len(pv) < 2:
                    break
                leaf = board.copy()
                for move in pv[:2]:
                    leaf.push(move)
                if leaf.is_game_over():
                    break
                pair.append({"fen": leaf.fen(), "moves": [move.uci() for move in pv[:2]],
                             "stockfish_cp": choice["score"].pov(board.turn).score(mate_score=10_000)})
            if len(pair) == 2 and pair[0]["stockfish_cp"] - pair[1]["stockfish_cp"] >= 30:
                pairs.append({"root": row["fen"], "game": row["game"], "leaves": pair})
        engine_name = engine.id["name"]
    return engine_name, pairs


def collect(dataset, output, stockfish, workers):
    data = json.loads(dataset.read_text())["splits"]
    result = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for split, limit in LIMITS.items():
            rows = data[split][:limit]
            jobs = [executor.submit(label_pairs, stockfish, rows[i:i + 60])
                    for i in range(0, len(rows), 60)]
            result[split] = []
            for job in jobs:
                engine, pairs = job.result()
                result[split].extend(pairs)
            print(f"{split}: {len(result[split])} ranked pairs", file=sys.stderr, flush=True)

    def keys(pair):
        return {" ".join(relative_fen(chess.Board(leaf["fen"])).split()[:4])
                for leaf in pair["leaves"]}

    reserved = {" ".join(relative_fen(chess.Board(row["fen"])).split()[:4])
                for row in data["test"]}
    reserved.update(key for pair in result["test"] for key in keys(pair))
    result["validation"] = [pair for pair in result["validation"] if not keys(pair) & reserved]
    reserved.update(key for pair in result["validation"] for key in keys(pair))
    reserved.update(" ".join(relative_fen(chess.Board(row["fen"])).split()[:4])
                    for row in data["validation"])
    result["train"] = [pair for pair in result["train"] if not keys(pair) & reserved]
    output.write_text(json.dumps({"stockfish": engine, "nodes": NODES, "splits": result}, indent=2) + "\n")


def pair_tensors(rows):
    return tensors([leaf for row in rows for leaf in row["leaves"]])


@torch.inference_mode()
def scores(model, data):
    boards, material, _ = data
    model.eval()
    return torch.cat([model(x, m) for x, m in zip(boards.split(64), material.split(64))])


def accuracy(prediction):
    pairs = prediction.reshape(-1, 2)
    return {"correct": (pairs[:, 0] > pairs[:, 1]).sum().item(), "pairs": len(pairs)}


def train(pairs_path, data_path, checkpoint, output):
    pairs = json.loads(pairs_path.read_text())["splits"]
    training, validation, held_out = (pair_tensors(pairs[split])
                                      for split in ("train", "validation", "test"))
    static_test = tensors(json.loads(data_path.read_text())["splits"]["test"])
    network = PositionNetwork()
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    before = {"validation": accuracy(scores(network, validation)),
              "test": accuracy(scores(network, held_out)), "static": metrics(network, static_test)}
    boards, material, labels = training
    reference = scores(network, training)
    optimizer = torch.optim.AdamW(network.parameters(), lr=2e-4)
    rng = torch.Generator().manual_seed(SEED)
    best = (-1, float("-inf"))
    history = []
    for epoch in range(1, 9):
        network.train()
        for group in torch.randperm(len(boards) // 2, generator=rng).split(32):
            batch = torch.stack((2 * group, 2 * group + 1), dim=1).flatten()
            pred = network(boards[batch], material[batch])
            difference = pred[::2] - pred[1::2]
            margin = (labels[batch][::2] - labels[batch][1::2]).clamp(0, 0.2)
            loss = (F.smooth_l1_loss(pred, labels[batch], beta=0.2) + 0.5 * F.relu(margin - difference).mean()
                    + 0.5 * F.mse_loss(pred, reference[batch]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        validation_scores = scores(network, validation)
        ranking = accuracy(validation_scores)
        error = (validation_scores - validation[-1]).abs().mean().item()
        history.append({"epoch": epoch, **ranking, "mae": error})
        key = (ranking["correct"], -error)
        if key > best:
            best = key
            best_weights = {name: value.clone() for name, value in network.state_dict().items()}
    network.load_state_dict(best_weights)
    torch.save({"model": network.state_dict()}, output)
    print(json.dumps({
        "source_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "pair_labels_sha256": hashlib.sha256(pairs_path.read_bytes()).hexdigest(),
        "before": before, "validation_history": history,
        "after": {"validation": accuracy(scores(network, validation)),
                  "test": accuracy(scores(network, held_out)), "static": metrics(network, static_test)},
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("collect")
    build.add_argument("dataset", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("stockfish", type=Path)
    fit = modes.add_parser("train")
    fit.add_argument("pairs", type=Path)
    fit.add_argument("dataset", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.mode == "collect":
        collect(args.dataset, args.output, args.stockfish, workers=3)
    else:
        train(args.pairs, args.dataset, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
