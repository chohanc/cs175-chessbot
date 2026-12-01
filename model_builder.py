"""Build a chess DQN model and player for training or evaluation.

Usage in training and evaluation scripts

    In main.py, call parse_args(training=True) to enable training options.
    In eval.py, call parse_args(training=False) to use evaluation options.

    Both calls return (args, model). Pass them to build_player(args, model).

    args, model = parse_args()
    player = build_player(args, model)
    filename = checkpoint_path(args, model_variant(model))

    With argv=None, parse_args reads the command line.
    In tests, pass the arguments directly:
        parse_args(["--model", "mlp"], training=False)

Command examples
    # recommend using default filename by not including a filename 
    # because default filename includes parameter values, otherwise you need to remember and use the same model parameters 
    python main.py --help
    python main.py --model cnn --games 100 --lr 0.0003 --batch-size 64
    python main.py --games 1 --max-plies 4 --checkpoint runs/smoke.pt
    python eval.py --model cnn --games 20 --checkpoint cnn_c32_b3.pt
    python eval.py --model mlp --hidden-size 256 --games 20

Shared arguments and defaults
    --model         cnn       Model architecture (cnn or mlp).
    --channels      32        CNN channel count (CNN only).
    --blocks        3         Number of residual blocks (CNN only).
    --hidden-size   128       Width of both hidden layers (MLP only).
    --games         10        Number of games to run.
    --max-plies     500       Maximum half-moves per game.
    --device        omitted   Use CUDA if available, otherwise CPU.
    --checkpoint    omitted   Generate a filename from the model architecture.
    -h, --help                Show the options for this script and exit.

Training-only arguments and defaults
    --lr            0.0001    Learning rate, also applied when resuming training.
    --batch-size    32        Replay batch size.
    --save-every    5         Save every N games and after the final game.

Checkpoint behavior
    The default CNN uses cnn_c32_b3.pt. The default MLP uses mlp_h128.pt.
    An MLP with --hidden-size 256 uses mlp_h256.pt.
    Training resumes an existing checkpoint or starts a new run and
    saves to the selected path. Evaluation loads an existing checkpoint.
    Match the model architecture to the checkpoint you load.

Evaluation behavior
    Set player.model.eval() after loading the checkpoint.
    Call player.select_move(state, legal_moves, training=False)
    to disable epsilon-greedy exploration.
"""

import argparse
import math
from pathlib import Path

from player import (
    CNNQNetwork,
    QNetwork,
    SelfLearningPlayer,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BLOCKS,
    DEFAULT_CHANNELS,
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_LR,
)


DEFAULT_MODEL = "cnn"
DEFAULT_GAMES = 10
DEFAULT_MAX_PLIES = 500
DEFAULT_SAVE_EVERY = 5


def add_model_args(parser):
    """Register model architecture options."""
    group = parser.add_argument_group("model")

    group.add_argument(
        "--model",
        choices=("cnn", "mlp"),
        default=DEFAULT_MODEL,
        help="network architecture (default: %(default)s)",
    )
    group.add_argument(
        "--channels",
        type=int,
        help=f"CNN channel count (default: {DEFAULT_CHANNELS})",
    )
    group.add_argument(
        "--blocks",
        type=int,
        help=f"CNN residual block count (default: {DEFAULT_BLOCKS})",
    )
    group.add_argument(
        "--hidden-size",
        type=int,
        help=f"width of both MLP hidden layers (default: {DEFAULT_HIDDEN_SIZE})",
    )


def add_player_args(parser):
    """Register model and player options shared by training and evaluation."""
    add_model_args(parser)

    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help="learning rate (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="replay batch size (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        help="torch device (default: CUDA if available, otherwise CPU)",
    )


def build_model(model=DEFAULT_MODEL, *, channels=None, blocks=None, hidden_size=None):
    """Build a fresh network using the defaults for the selected architecture."""
    if model == "cnn":
        if hidden_size is not None:
            raise ValueError("--hidden-size applies only to mlp")

        channels = DEFAULT_CHANNELS if channels is None else channels
        blocks = DEFAULT_BLOCKS if blocks is None else blocks

        if channels < 1:
            raise ValueError("--channels must be positive")
        if blocks < 0:
            raise ValueError("--blocks must be zero or greater")

        return CNNQNetwork(channels=channels, num_blocks=blocks)

    if model == "mlp":
        if channels is not None or blocks is not None:
            raise ValueError("--channels and --blocks apply only to cnn")

        hidden_size = DEFAULT_HIDDEN_SIZE if hidden_size is None else hidden_size

        if hidden_size < 1:
            raise ValueError("--hidden-size must be positive")

        return QNetwork(hidden_size=hidden_size)

    raise ValueError(f"Unknown model {model!r}. Choose cnn or mlp.")


def model_from_args(args):
    """Build the network selected by the command-line arguments."""
    return build_model(
        args.model,
        channels=args.channels,
        blocks=args.blocks,
        hidden_size=args.hidden_size,
    )


def parse_args(argv=None, *, training=True):
    description = (
        "Train a chess DQN through self-play."
        if training
        else "Evaluate a trained chess DQN."
    )
    parser = argparse.ArgumentParser(description=description)

    if training:
        add_player_args(parser)
    else:
        add_model_args(parser)
        parser.add_argument(
            "--device",
            help="torch device (default: CUDA if available, otherwise CPU)",
        )

    parser.add_argument(
        "--games",
        type=int,
        default=DEFAULT_GAMES,
        help="games to run (default: %(default)s)",
    )
    parser.add_argument(
        "--max-plies",
        type=int,
        default=DEFAULT_MAX_PLIES,
        help="maximum half-moves per game (default: %(default)s)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="checkpoint path (default: generated from model architecture)",
    )

    positive_args = ["games", "max_plies"]

    if training:
        parser.add_argument(
            "--save-every",
            type=int,
            default=DEFAULT_SAVE_EVERY,
            help="games between checkpoint saves (default: %(default)s)",
        )
        positive_args.extend(["batch_size", "save_every"])

    args = parser.parse_args(argv)

    for key in positive_args:
        if getattr(args, key) < 1:
            flag = "--" + key.replace("_", "-")
            parser.error(f"{flag} must be positive")

    if training and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")

    try:
        model = model_from_args(args)
    except ValueError as error:
        parser.error(str(error))

    return args, model


def build_player(args, model):
    return SelfLearningPlayer(
        model=model,
        lr=getattr(args, "lr", DEFAULT_LR),
        batch_size=getattr(args, "batch_size", DEFAULT_BATCH_SIZE),
        device=args.device,
    )

def model_variant(model):
    if isinstance(model, CNNQNetwork):
        return f"cnn_c{model.channels}_b{model.num_blocks}"

    return f"mlp_h{model.hidden_size}"


def checkpoint_path(args, variant):
    """Use the requested checkpoint path or generate one from the architecture."""
    return args.checkpoint or Path(f"{variant}.pt")
