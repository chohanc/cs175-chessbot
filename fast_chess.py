"""Time-bounded chess search with a trained, tapered piece-square evaluator."""

from collections import Counter
from functools import lru_cache
import time

import chess


PIECE_VALUES = (0, 100, 315, 335, 510, 950, 0)
FEATURES = 6 * 64 + 15
BISHOP_PAIR = 384
OPEN_ROOK, HALF_OPEN_ROOK, DOUBLED, ISOLATED, SHIELD = range(385, 390)
PASSED = 390
TEMPO = 398
ENDGAME_WEIGHTS = (48, 24)
MATE = 30_000
INFINITY = 32_000
FILES = chess.BB_FILES
FILE_NEIGHBORS = tuple((FILES[file - 1] if file else 0) |
                       (FILES[file + 1] if file < 7 else 0) for file in range(8))
PASSED_MASKS = tuple(
    tuple((FILES[chess.square_file(square)] | FILE_NEIGHBORS[chess.square_file(square)])
          & (chess.BB_ALL << (8 * (chess.square_rank(square) + 1)) if color == chess.WHITE
             else (1 << (8 * chess.square_rank(square))) - 1)
          for square in chess.SQUARES)
    for color in (chess.BLACK, chess.WHITE)
)


def phase(board):
    return min(24, board.knights.bit_count() + board.bishops.bit_count()
               + 2 * board.rooks.bit_count() + 4 * board.queens.bit_count())


@lru_cache(maxsize=8192)
def pawn_structure(own_pawns, their_pawns, color):
    result = []
    flip = 0 if color else 56
    for square in chess.scan_forward(own_pawns):
        file = chess.square_file(square)
        if (own_pawns & FILES[file]).bit_count() > 1:
            result.append(DOUBLED)
        if not own_pawns & FILE_NEIGHBORS[file]:
            result.append(ISOLATED)
        if not their_pawns & PASSED_MASKS[color][square]:
            result.append(PASSED + chess.square_rank(square ^ flip))
    return tuple(result)


def features(board):
    """Sparse, signed features from White's perspective."""
    pieces = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
        own = board.occupied_co[color]
        own_pawns = board.pawns & own
        their_pawns = board.pawns & board.occupied_co[not color]
        flip = 0 if color == chess.WHITE else 56
        for index, mask in enumerate(pieces):
            for square in chess.scan_forward(mask & own):
                yield index * 64 + (square ^ flip), sign
        if (board.bishops & own).bit_count() >= 2:
            yield BISHOP_PAIR, sign
        for square in chess.scan_forward(board.rooks & own):
            file_mask = FILES[chess.square_file(square)]
            if not own_pawns & file_mask:
                yield HALF_OPEN_ROOK if their_pawns & file_mask else OPEN_ROOK, sign
        for index in pawn_structure(own_pawns, their_pawns, color):
            yield index, sign
        king = board.king(color)
        home_ranks = chess.BB_RANKS[0] | chess.BB_RANKS[1] if color else chess.BB_RANKS[6] | chess.BB_RANKS[7]
        if chess.BB_SQUARES[king] & home_ranks:
            for _ in chess.scan_forward(chess.BB_KING_ATTACKS[king] & own_pawns):
                yield SHIELD, sign
    yield TEMPO, 1 if board.turn else -1


def material_prior():
    mid, end = [0] * FEATURES, [0] * FEATURES
    for piece in chess.PIECE_TYPES:
        for square in chess.SQUARES:
            file, rank = chess.square_file(square), chess.square_rank(square)
            center = 7 - abs(2 * file - 7) - abs(2 * rank - 7)
            index = (piece - 1) * 64 + square
            mid[index] = end[index] = PIECE_VALUES[piece]
            if piece == chess.PAWN:
                mid[index] += rank * 6 + center * 2
                end[index] += rank * 9
            elif piece == chess.KNIGHT:
                mid[index] += center * 7
                end[index] += center * 5
            elif piece == chess.BISHOP:
                mid[index] += center * 4
                end[index] += center * 3
            elif piece == chess.ROOK:
                mid[index] += 12 if rank == 6 else 0
                end[index] += center
            elif piece == chess.QUEEN:
                mid[index] += center - 4 * max(0, rank - 1)
                end[index] += center * 3
            else:
                mid[index] += -7 * rank + (22 if rank == 0 and file in (1, 2, 6, 7) else 0)
                end[index] += center * 6
    mid[BISHOP_PAIR:PASSED] = [30, 22, 10, -11, -13, 13]
    end[BISHOP_PAIR:PASSED] = [40, 12, 6, -14, -16, 0]
    mid[PASSED:TEMPO] = [0, 0, 6, 12, 21, 35, 60, 0]
    end[PASSED:TEMPO] = [0, 0, 10, 20, 40, 70, 115, 0]
    mid[TEMPO] = end[TEMPO] = 12
    return [mid, end]


class TaperedEvaluator:
    def __init__(self, weights, *, endgame_weights=None):
        mid, end = weights
        self.endgame_weights = endgame_weights
        # Precompute the unrounded blend and divide once after adding the features.
        self.tables = tuple(tuple(a * stage + b * (24 - stage) for a, b in zip(mid, end, strict=True))
                            for stage in range(25))

    def __call__(self, board):
        table = self.tables[phase(board)]
        score = sum(table[feature] * sign for feature, sign in features(board)) // 24
        if self.endgame_weights and board.occupied.bit_count() == 3 and (board.queens | board.rooks):
            # Drive the defending king toward a corner and bring the attacking king closer.
            stronger = bool(board.occupied_co[chess.WHITE] & (board.queens | board.rooks))
            enemy = board.king(not stronger)
            file, rank = chess.square_file(enemy), chess.square_rank(enemy)
            edge = (abs(2 * file - 7) + abs(2 * rank - 7)) // 2
            distance = 7 - chess.square_distance(board.king(stronger), enemy)
            edge_weight, distance_weight = self.endgame_weights
            bonus = edge_weight * edge + distance_weight * distance
            score += bonus if stronger else -bonus
        return score if board.turn else -score


def position_key(board):
    ep = board.ep_square if board.ep_square is not None and board.has_legal_en_passant() else None
    return (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
            board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK],
            board.turn, board.castling_rights, ep)


def repetitions_from(board):
    history = board.copy()
    counts = Counter()
    while True:
        counts[position_key(history)] += 1
        if not history.move_stack:
            return counts
        move = history.pop()
        if history.is_irreversible(move):
            return counts


class OutOfTime(Exception):
    pass


class FastSearch:
    """Iterative negamax with ordered moves, quiescence and automatic draws."""

    def __init__(self, evaluator, seconds=0.1, *, move_ranker=None, move_scorer=None,
                 use_partial_iteration=False, avoid_endgame_repetition=False):
        self.evaluator = evaluator
        self.seconds = seconds
        self.move_ranker = move_ranker
        self.move_scorer = move_scorer
        self.use_partial_iteration = use_partial_iteration
        self.avoid_endgame_repetition = avoid_endgame_repetition

    def tick(self):
        self.nodes += 1
        if not self.nodes & 63 and time.perf_counter() >= self.deadline:
            raise OutOfTime

    def ordered(self, board, moves, key, ply):
        first = self.pv_moves.get(key)
        killer = self.killers.get(ply)

        def priority(move):
            if move == first:
                return 40_000
            victim = board.piece_type_at(move.to_square)
            if victim is None and board.is_en_passant(move):
                victim = chess.PAWN
            if victim is not None or move.promotion is not None:
                return (20_000 + 10 * PIECE_VALUES[victim or 0]
                        - PIECE_VALUES[board.piece_type_at(move.from_square)]
                        + PIECE_VALUES[move.promotion or 0])
            if move == killer:
                return 10_000
            return self.history.get((board.turn, move), 0)

        if ply == 0 and self.move_ranker is not None:
            return sorted(moves, key=lambda move: (move == first, self.root_scores[move],
                                                   priority(move)), reverse=True)
        return sorted(moves, key=priority, reverse=True)

    def child(self, board, move, depth, alpha, beta, ply, qdepth):
        board.push(move)
        key = position_key(board)
        self.repetitions[key] += 1
        try:
            return -self.search(board, key, depth, -beta, -alpha, ply, qdepth)
        finally:
            self.repetitions[key] -= 1
            board.pop()

    def static_score(self, board, key):
        if self.score_cache is None:
            return self.evaluator(board)
        score = self.score_cache.get(key)
        if score is None:
            score = self.score_cache[key] = self.evaluator(board)
        return score

    def search(self, board, key, depth, alpha, beta, ply, qdepth):
        self.tick()
        checked = board.is_check()
        legal = board.generate_legal_moves()
        first = next(legal, None)
        if first is None:
            return -MATE + ply if checked else 0
        repetitions = self.repetitions[key]
        if board.halfmove_clock >= 150 or repetitions >= 5 or board.is_insufficient_material():
            return 0
        if (self.avoid_endgame_repetition and repetitions >= 3 and board.occupied.bit_count() == 3
                and (board.queens | board.rooks)):
            # In these won endgames, assume that the defender claims an available draw.
            return 0

        best = -INFINITY
        if depth == 0:
            if qdepth <= 0:
                return self.static_score(board, key)
            if checked:
                moves = [first, *legal]
            else:
                best = self.static_score(board, key)
                if best >= beta:
                    return best
                alpha = max(alpha, best)
                moves = [move for move in board.generate_legal_captures()]
                penultimate = chess.BB_RANKS[6 if board.turn else 1]
                if board.pawns & board.occupied_co[board.turn] & penultimate:
                    moves.extend(move for move in board.generate_legal_moves(
                        from_mask=board.pawns & penultimate) if move.promotion and not board.is_capture(move))
            next_depth, next_q = 0, qdepth - 1
        else:
            moves = [first, *legal]
            next_depth, next_q = depth - 1, qdepth

        best_move = None
        for move in self.ordered(board, moves, key, ply):
            score = self.child(board, move, next_depth, alpha, beta, ply + 1, next_q)
            if score > best:
                best, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                if depth and not board.is_capture(move) and move.promotion is None:
                    self.killers[ply] = move
                    move_key = board.turn, move
                    self.history[move_key] = min(9000, self.history.get(move_key, 0) + depth * depth)
                break
        if best_move is not None and depth:
            self.pv_moves[key] = best_move
        return best

    def select_move(self, state, legal_moves, training=False, search_depth=0):
        if not legal_moves:
            raise ValueError("No legal moves are available")
        history = state if isinstance(state, chess.Board) else chess.Board(state)
        board = history.copy(stack=False)
        key = position_key(board)
        self.deadline = time.perf_counter() + self.seconds
        self.repetitions = repetitions_from(history)
        self.nodes = 0
        self.completed_depth = 0
        self.completed_score = None
        self.pv_moves, self.killers, self.history = {}, {}, {}
        # Cache the board-only score. Draws still depend on the move history.
        self.score_cache = {} if type(self.evaluator) is TaperedEvaluator else None
        choices = [chess.Move.from_uci(move) for move in legal_moves]
        if self.move_ranker is not None:
            self.root_scores = self.move_ranker(board, choices)
        adjustments = self.move_scorer(board, choices) if self.move_scorer is not None else {}
        best_move = choices[0]
        for depth in range(1, (search_depth or 8) + 1):
            alpha = -INFINITY
            candidate = None
            try:
                for move in self.ordered(board, choices, key, 0):
                    adjustment = adjustments.get(move, 0)
                    threshold = alpha - adjustment if abs(alpha) < MATE - 100 else alpha
                    score = self.child(board, move, depth - 1, threshold, INFINITY, 1, 6)
                    if abs(score) < MATE - 100:
                        score += adjustment
                    if score > alpha:
                        alpha, candidate = score, move
                best_move = candidate
                self.pv_moves[key] = best_move
                self.completed_depth = depth
                self.completed_score = alpha
                if abs(alpha) >= MATE - 100 or time.perf_counter() >= self.deadline:
                    break
            except OutOfTime:
                # The previous best is searched first. Switch only after another
                # candidate has finished and beaten it at this depth.
                if self.use_partial_iteration and self.completed_depth and candidate is not None:
                    best_move = candidate
                break
        return best_move.uci()
