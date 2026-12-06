"""Label saved games with Stockfish and train a scalar chess evaluator."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys

import chess
import chess.engine
import torch
from torch.nn import functional as F

from player import encode_board, material_score
from position_evaluator import MATERIAL_SCALE, PositionNetwork, relative_fen, target_score
from tactical_training import HELD_OUT, SOURCES


SEED = 24
NODES = 25_000
LIMITS = {"train": 1800, "validation": 240, "test": 300}
SELFPLAY_OPENINGS = (
    "e4 e5 Nf3 Nf6", "e4 e5 Bc4 Nf6", "e4 e5 Nf3 Nc6 Bb5 a6",
    "e4 c5 Nf3 Nc6", "e4 c5 Nf3 e6", "e4 c5 c3 Nf6",
    "d4 d5 c4 c6", "d4 d5 Nf3 Nf6", "d4 d5 Bf4 Nf6",
    "d4 f5 c4 Nf6", "Nf3 d5 c4 e6", "Nf3 d5 d4 Nf6",
    "e4 g6 d4 Bg7", "d4 e6 c4 Nf6", "c4 Nf6 Nc3 e5",
    "e4 e5 f4 exf4", "e4 c5 Nc3 Nc6", "d4 d5 Nc3 Nf6",
)


def positions_from_games(training_limit):
    candidates = {split: [] for split in LIMITS}
    seen = set()
    for path in SOURCES:
        source = json.loads(Path(path).read_text())
        batches = source["batches"] if "batches" in source else source["variants"].values()
        for batch_index, batch in enumerate(batches):
            for game_index, game in enumerate(batch["games"]):
                moves = game["moves_uci"].split()
                split = HELD_OUT.get(" ".join(moves[:2]), "train")
                board = chess.Board()
                game_id = f"{path}/{batch_index}/{game_index}"
                for ply, move in enumerate(moves):
                    if 6 <= ply <= 85:
                        key = " ".join(relative_fen(board).split()[:4])
                        if key not in seen:
                            seen.add(key)
                            candidates[split].append((game_id, board.fen()))
                    board.push_uci(move)

    selected = {}
    rng = random.Random(SEED)
    for split, positions in candidates.items():
        rng.shuffle(positions)
        selected[split] = []
        per_game = Counter()
        limit = training_limit if split == "train" else LIMITS[split]
        for game_id, fen in positions:
            if per_game[game_id] == 20:
                continue
            selected[split].append((game_id, fen))
            per_game[game_id] += 1
            if len(selected[split]) == limit:
                break
        print(f"{split}: {len(selected[split])} positions from {len(per_game)} games", file=sys.stderr)
    return selected


def label_chunk(stockfish, rows):
    results = []
    with chess.engine.SimpleEngine.popen_uci(stockfish.resolve()) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        for game_id, fen in rows:
            board = chess.Board(fen)
            info = engine.analyse(board, chess.engine.Limit(nodes=NODES), game=object())
            cp = info["score"].pov(board.turn).score(mate_score=10_000)
            results.append({"game": game_id, "fen": fen, "stockfish_cp": cp})
        return engine.id["name"], results


def collect(output, stockfish, workers, training_limit):
    selected = positions_from_games(training_limit)
    data = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for split, rows in selected.items():
            chunks = [rows[i:i + 100] for i in range(0, len(rows), 100)]
            jobs = [executor.submit(label_chunk, stockfish, chunk) for chunk in chunks]
            data[split] = []
            for job in jobs:
                engine, labeled = job.result()
                data[split].extend(labeled)
                print(f"{split}: labeled {len(data[split])}/{len(rows)}", file=sys.stderr, flush=True)
    output.write_text(json.dumps({"stockfish": engine, "nodes": NODES, "splits": data}, indent=2) + "\n")


def selfplay_game(stockfish, index, opening):
    board = chess.Board()
    for san in opening.split():
        board.push_san(san)
    game = object()
    rows = []
    with chess.engine.SimpleEngine.popen_uci(stockfish.resolve()) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        while board.ply() < 90 and not board.is_game_over():
            if board.ply() % 2 == index % 2 and not board.is_repetition(2):
                info = engine.analyse(board, chess.engine.Limit(nodes=NODES), game=game)
                rows.append({"game": f"stockfish_selfplay/{index}", "fen": board.fen(),
                             "stockfish_cp": info["score"].pov(board.turn).score(mate_score=10_000)})
                move = info["pv"][0]
            else:
                move = engine.play(board, chess.engine.Limit(nodes=6_000), game=game).move
            board.push(move)
    return rows


def augment(source, output, stockfish, workers):
    dataset = json.loads(source.read_text())
    seen = {" ".join(relative_fen(chess.Board(row["fen"])).split()[:4])
            for rows in dataset["splits"].values() for row in rows}
    training = dataset["splits"]["train"]
    original_count = len(training)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(selfplay_game, stockfish, index, opening)
                for index, opening in enumerate(SELFPLAY_OPENINGS)]
        for index, job in enumerate(jobs, 1):
            for row in job.result():
                key = " ".join(relative_fen(chess.Board(row["fen"])).split()[:4])
                if key not in seen:
                    seen.add(key)
                    training.append(row)
            print(f"self-play {index}/{len(jobs)}: {len(training) - original_count} new positions",
                  file=sys.stderr, flush=True)
    dataset["selfplay_games"] = len(SELFPLAY_OPENINGS)
    output.write_text(json.dumps(dataset, indent=2) + "\n")


def tensors(rows):
    boards = [chess.Board(row["fen"]) for row in rows]
    return (torch.stack([encode_board(relative_fen(board)) for board in boards]),
            torch.tensor([material_score(board) for board in boards], dtype=torch.float32),
            torch.tensor([target_score(row["stockfish_cp"]) for row in rows], dtype=torch.float32))


@torch.inference_mode()
def metrics(model, dataset, *, material_scale=MATERIAL_SCALE, tempo=0.0):
    boards, material, labels = dataset
    if model is None:
        scores = torch.tanh(material / material_scale + tempo)
    else:
        model.eval()
        scores = torch.cat([model(x, m) for x, m in zip(boards.split(64), material.split(64))])
    clear = labels.abs() >= 0.15
    return {"mae": (scores - labels).abs().mean().item(),
            "sign_correct": ((scores.sign() == labels.sign()) & clear).sum().item(),
            "sign_positions": clear.sum().item(),
            "positions": len(labels)}


def fit_material(training):
    _, material, labels = training
    _, scale, tempo = min(
        ((torch.tanh(material / (scale / 2) + tempo / 20) - labels).abs().mean().item(),
         scale / 2, tempo / 20)
        for scale in range(4, 25) for tempo in range(-3, 4)
    )
    return {"material_scale": scale, "tempo": tempo}


def fit(initial, training, validation):
    torch.manual_seed(SEED)
    network = PositionNetwork()
    if initial:
        missing, unexpected = network.load_state_dict(initial, strict=False)
        if unexpected or any(not key.startswith("value_head.") for key in missing):
            raise ValueError("the DQN checkpoint must match the position evaluator backbone")
    optimizer = torch.optim.AdamW(network.parameters(), lr=8e-4)
    generator = torch.Generator().manual_seed(SEED)
    boards, material, labels = training
    best_error = float("inf")
    best = None
    history = []
    for epoch in range(1, 13):
        network.train()
        for indices in torch.randperm(len(labels), generator=generator).split(64):
            prediction = network(boards[indices], material[indices])
            loss = F.smooth_l1_loss(prediction, labels[indices], beta=0.2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        score = metrics(network, validation)
        history.append({"epoch": epoch, **score})
        if score["mae"] < best_error:
            best_error = score["mae"]
            best = {key: value.clone() for key, value in network.state_dict().items()}
    network.load_state_dict(best)
    return network, history


def train(dataset_path, checkpoint_path, output_dir):
    data = json.loads(dataset_path.read_text())["splits"]
    datasets = {split: tensors(rows) for split, rows in data.items()}
    source = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model"]
    backbone = {name: value for name, value in source.items()
                if name.startswith(("input_layer.", "blocks."))}
    if not backbone:
        raise ValueError("the warm start requires a CNN checkpoint")
    report = {
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "initial_checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "training_positions": len(data["train"]),
        "material": {split: metrics(None, datasets[split]) for split in ("validation", "test")},
    }
    calibration = fit_material(datasets["train"])
    report["calibrated_material"] = {
        **calibration, **{split: metrics(None, datasets[split], **calibration)
                          for split in ("validation", "test")},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = {}
    for name, initial in (("fresh", None), ("warm_started", backbone)):
        network, history = fit(initial, datasets["train"], datasets["validation"])
        validation = metrics(network, datasets["validation"])
        candidates[name] = network
        report[name] = {"validation": validation, "history": history}
        torch.save({"model": network.state_dict()}, output_dir / f"position_{name}.pt")
        print(f"{name}: validation MAE {validation['mae']:.4f}", file=sys.stderr, flush=True)
    report["selected_on_validation"] = min(candidates, key=lambda name: report[name]["validation"]["mae"])
    for name, network in candidates.items():
        report[name]["test"] = metrics(network, datasets["test"])
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("collect")
    build.add_argument("output", type=Path)
    build.add_argument("stockfish", type=Path)
    build.add_argument("--workers", type=int, default=3)
    build.add_argument("--train-positions", type=int, default=LIMITS["train"])
    extra = modes.add_parser("augment")
    extra.add_argument("dataset", type=Path)
    extra.add_argument("output", type=Path)
    extra.add_argument("stockfish", type=Path)
    extra.add_argument("--workers", type=int, default=3)
    fit_parser = modes.add_parser("train")
    fit_parser.add_argument("dataset", type=Path)
    fit_parser.add_argument("checkpoint", type=Path)
    fit_parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.mode == "collect":
        if args.workers < 1 or args.train_positions < 1:
            parser.error("workers and training positions must be positive")
        collect(args.output, args.stockfish, args.workers, args.train_positions)
    elif args.mode == "augment":
        if args.workers < 1:
            parser.error("workers must be positive")
        augment(args.dataset, args.output, args.stockfish, args.workers)
    else:
        train(args.dataset, args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
