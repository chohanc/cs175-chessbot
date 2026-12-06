"""Build a chess DQN from CLI settings or a saved model_config."""
import argparse
import math
from pathlib import Path

import torch
from player import (
    CNNQNetwork, QNetwork, SelfLearningPlayer, DEFAULT_CHANNELS, DEFAULT_BLOCKS,
    DEFAULT_HIDDEN_SIZE, DEFAULT_LR, DEFAULT_BATCH_SIZE,
)

DEFAULT_MODEL = "cnn"
DEFAULT_GAMES = 10
DEFAULT_MAX_PLIES = 500
DEFAULT_SAVE_EVERY = 5


def add_model_args(parser):
    group = parser.add_argument_group("model")
    group.add_argument("--model", choices=("cnn", "mlp"))
    group.add_argument("--channels", type=int)
    group.add_argument("--blocks", type=int)
    group.add_argument("--hidden-size", type=int)


def add_player_args(parser):
    add_model_args(parser)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device")


def build_model(model=DEFAULT_MODEL, *, channels=None, blocks=None, hidden_size=None):
    if model == "cnn":
        channels = DEFAULT_CHANNELS if channels is None else channels
        blocks = DEFAULT_BLOCKS if blocks is None else blocks
        if hidden_size is not None or channels < 1 or blocks < 0:
            raise ValueError("CNN requires channels >= 1, blocks >= 0 and no --hidden-size")
        return CNNQNetwork(channels=channels, num_blocks=blocks)
    if model == "mlp":
        hidden_size = DEFAULT_HIDDEN_SIZE if hidden_size is None else hidden_size
        if channels is not None or blocks is not None or hidden_size < 1:
            raise ValueError("MLP requires hidden-size >= 1 and no --channels or --blocks")
        return QNetwork(hidden_size=hidden_size)
    raise ValueError(f"Unknown model {model!r}")


def model_from_args(args):
    return build_model(args.model or DEFAULT_MODEL, channels=args.channels,
                       blocks=args.blocks, hidden_size=args.hidden_size)


def parse_args(argv=None, *, training=True):
    parser = argparse.ArgumentParser(description="Train or evaluate a chess DQN.")
    if training:
        add_player_args(parser)
        parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY)
    else:
        add_model_args(parser)
        parser.add_argument("--device")
        parser.add_argument("--material-weight", type=float, default=0.0,
                            help="material advantage in Q-value units per pawn")
    parser.add_argument("--games", type=int, default=DEFAULT_GAMES)
    parser.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--search-depth", type=int, default=0,
                        help="lookahead in plies (0 = pure DQN)")
    args = parser.parse_args(argv)
    positive = ["games", "max_plies"]
    if training:
        positive.extend(["batch_size", "save_every"])
        if not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("--lr must be finite and positive")
    elif not math.isfinite(args.material_weight) or args.material_weight < 0:
        parser.error("--material-weight must be finite and nonnegative")
    for key in positive:
        if getattr(args, key) < 1:
            parser.error("--" + key.replace("_", "-") + " must be positive")
    if args.search_depth < 0:
        parser.error("--search-depth must be zero or greater")
    if not training and args.material_weight and args.search_depth == 0:
        parser.error("--material-weight requires a positive --search-depth")

    if args.checkpoint and args.checkpoint.is_file():
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = checkpoint.get("model_config") or {}
        for key in ("model", "channels", "blocks", "hidden_size"):
            if key in config:
                requested = getattr(args, key)
                if requested is not None and requested != config[key]:
                    parser.error(f"--{key.replace('_', '-')} conflicts with checkpoint")
                setattr(args, key, config[key])
        del checkpoint
    args.model = args.model or DEFAULT_MODEL
    try:
        model = model_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    return args, model


def build_player(args, model):
    return SelfLearningPlayer(model=model, lr=getattr(args, "lr", DEFAULT_LR),
                              batch_size=getattr(args, "batch_size", DEFAULT_BATCH_SIZE),
                              device=args.device)


def model_variant(model):
    if isinstance(model, CNNQNetwork):
        return f"cnn_c{model.channels}_b{model.num_blocks}"
    return f"mlp_h{model.hidden_size}"


def checkpoint_path(args, variant):
    return args.checkpoint or Path(f"{variant}.pt")
