"""Fine-tune the DQN on Stockfish-labeled positions with immediate material risks."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

import chess
import chess.engine
import torch
from torch.nn import functional as F

from player import NUM_ACTIONS, encode_board, material_score, move_to_id
from search_benchmark import DEPTH, MATERIAL_WEIGHT, MaterialSearchPlayer, load_player


SEED = 24
NODES = 15_000
LIMITS = {"train": 240, "validation": 60, "test": 100}
HELD_OUT = {
    "e2e4 e7e6": "validation", "c2c4 e7e5": "validation",
    "e2e4 c7c6": "test", "d2d4 g8f6": "test",
}
SOURCES = (
    "trained_vs_fresh.json", "search_vs_stockfish18.json",
    "quiescence_vs_stockfish18.json", "trained_vs_material.json",
    "material_search_depth2.json", "material_search_depth3.json",
)


def material_losses(board):
    """Measure the worst material loss after a move and one opposing reply."""
    start = material_score(board)
    losses = {}
    for move in list(board.legal_moves):
        board.push(move)
        worst = -material_score(board)
        for reply in list(board.legal_moves):
            if board.is_capture(reply) or reply.promotion:
                board.push(reply)
                worst = min(worst, material_score(board))
                board.pop()
        board.pop()
        losses[move.uci()] = start - worst
    return losses


def collect(output, stockfish, training_limit):
    limits = {**LIMITS, "train": training_limit}
    rng = random.Random(SEED)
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
                    if 8 <= ply <= 64:
                        fen = board.fen()
                        key = " ".join(fen.split()[:4])
                        if key not in seen:
                            seen.add(key)
                            candidates[split].append((game_id, fen))
                    board.push_uci(move)

    data = {}
    with chess.engine.SimpleEngine.popen_uci(stockfish.resolve()) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        for split, positions in candidates.items():
            rng.shuffle(positions)
            data[split] = []
            per_game = Counter()
            for game_id, fen in positions:
                if per_game[game_id] >= 10:
                    continue
                board = chess.Board(fen)
                losses = material_losses(board)
                if not losses or min(losses.values()) >= 3 or max(losses.values()) < 3:
                    continue
                info = engine.analyse(board, chess.engine.Limit(nodes=NODES), game=object())
                teacher = info["pv"][0].uci()
                if losses[teacher] >= 3:
                    continue
                data[split].append({"game": game_id, "fen": fen, "teacher": teacher,
                                    "losses": losses})
                per_game[game_id] += 1
                if len(data[split]) == limits[split]:
                    break
            print(f"{split}: {len(data[split])} positions from {len(per_game)} games", file=sys.stderr)
            if not data[split]:
                raise RuntimeError(f"no usable {split} positions")
        engine_name = engine.id["name"]
    output.write_text(json.dumps({"stockfish": engine_name, "nodes": NODES,
                                  "splits": data}, indent=2) + "\n")


def tensors(rows):
    boards = torch.stack([encode_board(row["fen"]) for row in rows])
    legal = torch.zeros((len(rows), NUM_ACTIONS), dtype=torch.bool)
    safe = torch.zeros_like(legal)
    teachers = torch.tensor([move_to_id(row["teacher"]) for row in rows])
    for i, row in enumerate(rows):
        for move, loss in row["losses"].items():
            legal[i, move_to_id(move)] = True
            safe[i, move_to_id(move)] = loss < 3
    return boards, legal, safe, teachers


def mirror_training(dataset):
    held_out = {" ".join(row["fen"].split()[:4])
                for split in ("validation", "test") for row in dataset[split]}
    training = list(dataset["train"])
    for row in dataset["train"]:
        fen = chess.Board(row["fen"]).mirror().fen()
        if " ".join(fen.split()[:4]) in held_out:
            continue
        mirrored = {}
        for uci, loss in row["losses"].items():
            move = chess.Move.from_uci(uci)
            reversed_move = chess.Move(chess.square_mirror(move.from_square),
                                       chess.square_mirror(move.to_square), promotion=move.promotion)
            mirrored[uci] = (reversed_move.uci(), loss)
        training.append({
            "fen": fen, "teacher": mirrored[row["teacher"]][0], "losses": dict(mirrored.values()),
        })
    return training


def move_metrics(player, rows, depth):
    unsafe, teacher = 0, 0
    for row in rows:
        move = player.select_move(row["fen"], list(row["losses"]), training=False, search_depth=depth)
        unsafe += row["losses"][move] >= 3
        teacher += move == row["teacher"]
    return {"positions": len(rows), "unsafe_moves": unsafe, "teacher_moves": teacher}


def fine_tune(player, original, training, validation, method):
    boards, legal, safe, teachers = training
    generator = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(player.model.parameters(), lr=3e-4)
    best_key = None
    best_weights = None
    history = []
    for epoch in range(1, 17):
        player.model.train()
        for batch in torch.randperm(len(boards), generator=generator).split(32):
            pred = player.model(boards[batch])
            valid = legal[batch]
            logits = (pred / 0.1).masked_fill(~valid, -torch.inf)
            imitation = F.cross_entropy(logits, teachers[batch])
            preservation = F.mse_loss(pred[valid], original[batch][valid])
            loss = imitation + 2 * preservation
            if method == "safety":
                unsafe_loss = (logits.logsumexp(dim=1) -
                               logits.masked_fill(~safe[batch], -torch.inf).logsumexp(dim=1)).mean()
                loss = 0.25 * imitation + unsafe_loss + 2 * preservation
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 4 == 0:
            player.model.eval()
            metrics = move_metrics(player, validation, 0)
            history.append({"epoch": epoch, **metrics})
            key = (metrics["unsafe_moves"], -metrics["teacher_moves"])
            if best_key is None or key < best_key:
                best_key = key
                best_weights = {name: value.clone() for name, value in player.model.state_dict().items()}
    player.model.load_state_dict(best_weights)
    return history


def train(dataset_path, checkpoint_path, output_dir, mirror):
    dataset = json.loads(dataset_path.read_text())["splits"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    rows = mirror_training(dataset) if mirror else dataset["train"]
    training = tensors(rows)
    baseline = load_player(checkpoint, MATERIAL_WEIGHT)
    with torch.no_grad():
        original = torch.cat([baseline.model(chunk) for chunk in training[0].split(32)])
    candidates = {"original": baseline}
    history = {}
    for method in ("teacher", "safety"):
        player = load_player(checkpoint, MATERIAL_WEIGHT)
        history[method] = fine_tune(player, original, training, dataset["validation"], method)
        candidates[method] = player
        print(f"{method}: training and validation complete", file=sys.stderr)

    validation = {name: move_metrics(bot, dataset["validation"], DEPTH)
                  for name, bot in candidates.items()}
    selected = min(validation, key=lambda name: (validation[name]["unsafe_moves"],
                                                 -validation[name]["teacher_moves"]))
    report = {
        "source_checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "training_positions": len(rows), "color_mirroring": mirror,
        "validation_during_training": history, "validation_at_depth_2": validation,
        "selected_on_validation": selected, "test": {},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, bot in candidates.items():
        report["test"][name] = {
            f"depth_{depth}": move_metrics(bot, dataset["test"], depth) for depth in (0, DEPTH)
        }
        print(f"{name}: held-out evaluation complete", file=sys.stderr)
        if name != "original":
            weights = bot.model.state_dict()
            torch.save({
                "model_config": checkpoint["model_config"], "model": weights, "target_model": weights,
                "optimizer": bot.optimizer.state_dict(), "epsilon": checkpoint["epsilon"],
                "training_steps": checkpoint["training_steps"], "games_trained": checkpoint["games_trained"],
                "fine_tune": name,
            }, output_dir / f"tactical_{name}.pt")
    material_only = MaterialSearchPlayer(device="cpu", material_weight=MATERIAL_WEIGHT)
    report["test"]["material_only"] = {"depth_2": move_metrics(material_only, dataset["test"], DEPTH)}
    print(json.dumps(report, indent=2))


def audit(dataset_path, original_path, candidate_path, stockfish):
    data = json.loads(dataset_path.read_text())["splits"]["test"]
    bots = [load_player(torch.load(path, map_location="cpu", weights_only=True), MATERIAL_WEIGHT)
            for path in (original_path, candidate_path)]
    nodes = 25_000
    results = []
    with chess.engine.SimpleEngine.popen_uci(stockfish.resolve()) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        for row in data:
            board = chess.Board(row["fen"])
            legal = list(row["losses"])
            moves = [chess.Move.from_uci(bot.select_move(
                row["fen"], legal, training=False, search_depth=DEPTH)) for bot in bots]
            scores = {}
            for move in dict.fromkeys(moves):
                info = engine.analyse(board, chess.engine.Limit(nodes=nodes),
                                      root_moves=[move], game=object())
                scores[move] = info["score"].pov(board.turn).score(mate_score=10_000)
            results.append({"fen": row["fen"], "moves": [move.uci() for move in moves],
                            "scores": [scores[move] for move in moves]})
        print(json.dumps({
            "stockfish": engine.id["name"], "nodes_per_move": nodes, "search_depth": DEPTH,
            "checkpoints": [original_path.name, candidate_path.name], "results": results,
        }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("collect")
    build.add_argument("dataset", type=Path)
    build.add_argument("stockfish", type=Path)
    build.add_argument("--train-positions", type=int, default=LIMITS["train"])
    fit = modes.add_parser("train")
    fit.add_argument("dataset", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument("output_dir", type=Path)
    fit.add_argument("--mirror", action="store_true")
    check = modes.add_parser("audit")
    check.add_argument("dataset", type=Path)
    check.add_argument("original", type=Path)
    check.add_argument("candidate", type=Path)
    check.add_argument("stockfish", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    if args.mode == "collect":
        if args.train_positions < 1:
            parser.error("--train-positions must be positive")
        collect(args.dataset, args.stockfish, args.train_positions)
    elif args.mode == "train":
        train(args.dataset, args.checkpoint, args.output_dir, args.mirror)
    else:
        audit(args.dataset, args.original, args.candidate, args.stockfish)


if __name__ == "__main__":
    main()
