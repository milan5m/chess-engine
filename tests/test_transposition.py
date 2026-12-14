import chess

from chess_engine.transposition import (
    EXACT,
    LOWER,
    MATE_SCORE,
    UPPER,
    TranspositionTable,
    position_key,
    score_from_tt,
    score_to_tt,
)


def test_mate_scores_round_trip():
    for score in (MATE_SCORE - 5, -MATE_SCORE + 7, 123, -45, 0):
        for ply in (0, 3, 10):
            assert score_from_tt(score_to_tt(score, ply), ply) == score


def test_mate_score_is_stored_relative_to_node():
    # "Mate in 5 plies from the root", seen at ply 3, is "mate in 2 plies" from that node.
    assert score_to_tt(MATE_SCORE - 5, 3) == MATE_SCORE - 2


def test_store_and_probe():
    tt = TranspositionTable(size_mb=1)
    board = chess.Board()
    key = position_key(board)
    move = chess.Move.from_uci("e2e4")
    tt.store(key, depth=4, score=30, bound=EXACT, move=move)
    entry = tt.probe(key)
    assert entry is not None
    assert (entry.depth, entry.score, entry.bound, entry.move) == (4, 30, EXACT, move)


def test_shallow_bound_does_not_overwrite_deeper_entry():
    tt = TranspositionTable(size_mb=1)
    key = position_key(chess.Board())
    tt.store(key, depth=6, score=10, bound=LOWER, move=chess.Move.from_uci("d2d4"))
    tt.store(key, depth=2, score=-50, bound=UPPER, move=chess.Move.from_uci("a2a3"))
    assert tt.probe(key).depth == 6


def test_same_position_by_transposition_has_same_key():
    a = chess.Board()
    for move in ("g1f3", "g8f6", "b1c3"):
        a.push_uci(move)
    b = chess.Board()
    for move in ("b1c3", "g8f6", "g1f3"):
        b.push_uci(move)
    assert position_key(a) == position_key(b)


def test_table_respects_size_limit():
    tt = TranspositionTable(size_mb=1)
    tt.max_entries = 10
    board = chess.Board()
    for move in list(board.legal_moves):
        board.push(move)
        tt.store(position_key(board), 1, 0, EXACT, None)
        board.pop()
    assert len(tt) == 10
    assert tt.hashfull() == 1000
