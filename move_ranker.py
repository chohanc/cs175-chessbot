"""A lightweight model for ordering the legal moves at the root of a search."""

import chess

from fast_chess import PIECE_VALUES, phase


def capture_threats(board):
    """Estimate what the opponent can win immediately with a legal capture."""
    biggest_victim = biggest_gain = attacked_pieces = 0
    for reply in board.generate_legal_captures():
        target = reply.to_square
        victim = chess.PAWN if board.is_en_passant(reply) else board.piece_type_at(target)
        value = PIECE_VALUES[victim]
        trade = PIECE_VALUES[board.piece_type_at(reply.from_square)]
        if reply.promotion:
            value += PIECE_VALUES[reply.promotion] - PIECE_VALUES[chess.PAWN]
        defended = board.is_attacked_by(not board.turn, target)
        biggest_victim = max(biggest_victim, value)
        biggest_gain = max(biggest_gain, value - trade * defended)
        attacked_pieces |= chess.BB_SQUARES[target]
    return biggest_victim / 100, biggest_gain / 100, attacked_pieces.bit_count()


def move_features(board, moves, evaluator, *, include_replies=False):
    color = board.turn
    flip = 0 if color else 56
    stage = phase(board) / 24
    before = evaluator(board)
    for move in moves:
        source, target = move.from_square ^ flip, move.to_square ^ flip
        file, rank = chess.square_file(target), chess.square_rank(target)
        piece = board.piece_type_at(move.from_square)
        victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        value = PIECE_VALUES[piece] / 100
        capture = PIECE_VALUES[victim or 0] / 100
        attacked_before = board.is_attacked_by(not color, move.from_square)
        castle = board.is_castling(move)
        board.push(move)
        try:
            attacked_after = board.is_attacked_by(not color, move.to_square)
            defended_after = board.is_attacked_by(color, move.to_square)
            row = (
                max(-10, min(10, (-evaluator(board) - before) / 100)),
                capture, capture - value if victim else 0,
                value * attacked_before, value * attacked_after,
                value * attacked_after * (not defended_after),
                board.is_check(), castle, bool(move.promotion),
                (7 - abs(2 * file - 7) - abs(2 * rank - 7)) / 7,
                (rank - chess.square_rank(source)) / 7,
                *(piece == kind for kind in chess.PIECE_TYPES),
                *(stage * (piece == kind) for kind in chess.PIECE_TYPES),
            )
            if include_replies:
                row += capture_threats(board)
        finally:
            board.pop()
        yield row


class MoveRanker:
    def __init__(self, weights, evaluator):
        self.weights = weights
        self.evaluator = evaluator

    def __call__(self, board, moves):
        return {
            move: sum(weight * feature for weight, feature in zip(self.weights, features, strict=True))
            for move, features in zip(moves, move_features(board, moves, self.evaluator), strict=True)
        }


class MoveScorer:
    """Apply a small learned correction in centipawns to each root search score."""

    def __init__(self, weights, evaluator):
        self.weights = weights
        self.evaluator = evaluator

    def __call__(self, board, moves):
        adjustments = {}
        rows = move_features(board, moves, self.evaluator, include_replies=True)
        for move, features in zip(moves, rows, strict=True):
            score = sum(weight * feature for weight, feature in zip(self.weights, features, strict=True))
            adjustments[move] = round(max(-75, min(75, score)))
        return adjustments
