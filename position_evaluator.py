"""Stockfish-supervised position scoring for the existing alpha-beta search."""

import math

import chess
import torch
from torch import nn

from player import DEFAULT_BLOCKS, DEFAULT_CHANNELS, MATE_SCORE, ResidualBlock
from player import SelfLearningPlayer, encode_board, material_score


MATERIAL_SCALE = 6.0
STOCKFISH_SCALE = 400.0


def relative_fen(board):
    return (board if board.turn == chess.WHITE else board.mirror()).fen()


class PositionNetwork(nn.Module):
    """Predict a bounded position score with a material prior."""

    def __init__(self, channels=DEFAULT_CHANNELS, blocks=DEFAULT_BLOCKS):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Conv2d(18, channels, 3, padding=1), nn.ReLU())
        self.blocks = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.value_head = nn.Sequential(nn.Flatten(), nn.Linear(channels * 64, 64),
                                        nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.value_head[-1].weight)
        nn.init.zeros_(self.value_head[-1].bias)

    def forward(self, positions, material):
        features = self.blocks(self.input_layer(positions))
        correction = self.value_head(features).squeeze(-1)
        return torch.tanh(material / MATERIAL_SCALE + correction)


class PositionSearchPlayer(SelfLearningPlayer):
    """Use a position network as the leaf evaluator."""

    def __init__(self, network, *, search_claim_draw=True):
        super().__init__(model=network, device="cpu", search_claim_draw=search_claim_draw)
        self.model.eval()

    def select_move(self, state, legal_moves, training=False, search_depth=1):
        if search_depth < 1:
            raise ValueError("the position evaluator requires a positive search depth")
        return super().select_move(state, legal_moves, training=training, search_depth=search_depth)

    def evaluate_position(self, board):
        if board.is_checkmate():
            return -MATE_SCORE
        if board.is_game_over(claim_draw=self.search_claim_draw):
            return 0.0
        with torch.inference_mode():
            positions = encode_board(relative_fen(board)).unsqueeze(0)
            material = torch.tensor([material_score(board)], dtype=torch.float32)
            return self.model(positions, material).item()


def target_score(centipawns):
    return math.tanh(centipawns / STOCKFISH_SCALE)
