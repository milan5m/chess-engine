import random

import chess
import pytest

from chess_engine.evaluation import TEMPO_BONUS, ClassicalEvaluator, is_insufficient_material

evaluator = ClassicalEvaluator()


def random_positions(count: int, seed: int = 42):
    """Generate positions by playing random moves from the start."""
    rng = random.Random(seed)
    positions = []
    while len(positions) < count:
        board = chess.Board()
        for _ in range(rng.randint(4, 80)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        positions.append(board)
    return positions


def test_start_position_is_balanced():
    # Only the small bonus for having the move remains.
    assert evaluator.evaluate(chess.Board()) == TEMPO_BONUS


@pytest.mark.parametrize("board", random_positions(50))
def test_evaluation_is_color_symmetric(board):
    """Swapping colors (and side to move) must give exactly the same score."""
    assert evaluator.evaluate(board) == evaluator.evaluate(board.mirror())


def test_score_is_from_side_to_move_perspective():
    # White is a queen up.
    white_to_move = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    black_to_move = chess.Board("4k3/8/8/8/8/8/8/3QK3 b - - 0 1")
    assert evaluator.evaluate(white_to_move) > 800
    assert evaluator.evaluate(black_to_move) < -800


def test_material_ordering():
    """More valuable extra pieces give higher scores."""
    base = "4k3/p7/8/8/8/8/3{}4/4K3 w - - 0 1"  # black pawn avoids a material draw
    scores = [evaluator.evaluate(chess.Board(base.format(piece))) for piece in "PNRQ"]
    assert scores == sorted(scores)


def test_centralized_knight_is_better_than_knight_on_rim():
    center = chess.Board("4k3/pppppppp/8/8/3N4/8/PPPPPPPP/4K3 w - - 0 1")
    rim = chess.Board("4k3/pppppppp/8/8/N7/8/PPPPPPPP/4K3 w - - 0 1")
    assert evaluator.evaluate(center) > evaluator.evaluate(rim)


@pytest.mark.parametrize("fen", [
    "8/8/4k3/8/8/3K4/8/8 w - - 0 1",      # K vs K
    "8/8/4k3/8/8/3K4/8/5B2 w - - 0 1",    # K+B vs K
    "8/8/4k3/8/8/3K4/8/5N2 b - - 0 1",    # K+N vs K
])
def test_insufficient_material_is_a_draw(fen):
    board = chess.Board(fen)
    assert is_insufficient_material(board)
    assert evaluator.evaluate(board) == 0


def test_sufficient_material_is_not_flagged():
    assert not is_insufficient_material(chess.Board("8/8/4k3/8/8/3K4/8/4R3 w - - 0 1"))
    assert not is_insufficient_material(chess.Board("8/8/4k3/8/8/3K4/4P3/8 w - - 0 1"))
