"""Alpha-beta search.

Overview of the techniques used (each one is explained where it is
implemented):

* **Negamax alpha-beta** with **principal variation search (PVS)**
* **Iterative deepening**: search depth 1, 2, 3, ... until time runs out.
  Each iteration fills the transposition table, which makes the next one
  faster thanks to better move ordering.
* **Transposition table** (see :mod:`chess_engine.transposition`)
* **Move ordering**: TT move, then captures by MVV-LVA (most valuable
  victim, least valuable attacker), killer moves, history heuristic
* **Quiescence search**: at the end of the main search, keep searching
  captures until the position is "quiet" to avoid the horizon effect
* **Null-move pruning**, **late move reductions** and **check extensions**
* **Time management** for real games with a chess clock
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import chess

from .evaluation import PIECE_VALUE, ClassicalEvaluator, Evaluator, is_insufficient_material
from .transposition import (
    EXACT,
    LOWER,
    MATE_SCORE,
    MATE_THRESHOLD,
    UPPER,
    TranspositionTable,
    position_key,
    score_from_tt,
    score_to_tt,
)

INFINITY = 1_000_000
MAX_PLY = 128

# Move ordering priorities (higher = searched earlier).
_TT_MOVE_SCORE = 10_000_000
_CAPTURE_SCORE = 1_000_000
_KILLER_SCORES = (900_000, 800_000)

_NULL_MOVE_REDUCTION = 2
_DELTA_MARGIN = 200          # quiescence delta pruning safety margin
_TIME_CHECK_INTERVAL = 1024  # check the clock every N nodes
_MOVE_OVERHEAD_MS = 50       # safety buffer for network / GUI latency


class SearchAborted(Exception):
    """Raised inside the search when time is up or ``stop`` was requested."""


@dataclass
class SearchLimits:
    """What the GUI (or the user) allows the search to use.

    All times are in milliseconds. Unset values mean "no limit".
    """

    depth: int | None = None
    movetime: int | None = None
    nodes: int | None = None
    wtime: int | None = None
    btime: int | None = None
    winc: int = 0
    binc: int = 0
    movestogo: int | None = None
    infinite: bool = False


@dataclass
class SearchInfo:
    """Progress report after each completed iteration (UCI ``info`` line)."""

    depth: int
    seldepth: int
    score: int
    nodes: int
    time_ms: int
    pv: list[chess.Move]
    hashfull: int = 0

    @property
    def nps(self) -> int:
        return self.nodes * 1000 // max(1, self.time_ms)

    @property
    def mate_in(self) -> int | None:
        """Moves (not plies) until mate, negative if we get mated."""
        if abs(self.score) <= MATE_THRESHOLD:
            return None
        plies = MATE_SCORE - abs(self.score)
        moves = (plies + 1) // 2
        return moves if self.score > 0 else -moves


@dataclass
class SearchResult:
    best_move: chess.Move | None
    score: int
    depth: int
    nodes: int
    time_ms: int
    pv: list[chess.Move] = field(default_factory=list)


def allocate_time(limits: SearchLimits, turn: chess.Color) -> tuple[float | None, float | None]:
    """Decide how long to think, returns ``(soft_limit, hard_limit)`` in seconds.

    * The **soft** limit is checked between iterations: we do not start a
      new depth once it is exceeded (that iteration would not finish anyway).
    * The **hard** limit aborts the search in the middle of an iteration.
    """
    if limits.infinite:
        return None, None
    if limits.movetime is not None:
        budget = max(10, limits.movetime - _MOVE_OVERHEAD_MS) / 1000
        return budget, budget

    remaining = limits.wtime if turn == chess.WHITE else limits.btime
    if remaining is None:
        return None, None
    increment = limits.winc if turn == chess.WHITE else limits.binc

    moves_to_go = limits.movestogo or 30
    usable = max(10, remaining - _MOVE_OVERHEAD_MS)
    target = usable / moves_to_go + increment * 0.75
    soft = min(target, usable * 0.4)
    hard = min(soft * 3, usable * 0.5)
    return soft / 1000, hard / 1000


class Searcher:
    """Finds the best move in a position.

    A single instance is meant to be reused across the moves of a game so
    that the transposition table and history statistics carry over.
    """

    def __init__(self, evaluator: Evaluator | None = None, hash_mb: int = 128) -> None:
        self.evaluator: Evaluator = evaluator or ClassicalEvaluator()
        self.tt = TranspositionTable(hash_mb)
        self._stop = False
        self.new_game()

    # --- public API -----------------------------------------------------------

    def new_game(self) -> None:
        """Forget everything learned in a previous game."""
        self.tt.clear()
        self._history_table = [[[0] * 64 for _ in range(64)] for _ in range(2)]

    def stop(self) -> None:
        """Ask a running search (in another thread) to finish as soon as possible."""
        self._stop = True

    def search(self, board: chess.Board, limits: SearchLimits | None = None,
               on_info: Callable[[SearchInfo], None] | None = None) -> SearchResult:
        """Run iterative deepening and return the best move found."""
        limits = limits or SearchLimits(depth=5)
        board = board.copy()  # never touch the caller's board
        self._prepare(board, limits)

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return SearchResult(None, 0, 0, 0, 0)

        best_move, best_score, completed_depth = legal_moves[0], 0, 0
        pv: list[chess.Move] = [best_move]
        max_depth = min(limits.depth or MAX_PLY, MAX_PLY)
        root_ply = len(board.move_stack)

        for depth in range(1, max_depth + 1):
            self._root_best = None
            try:
                score = self._negamax(board, depth, -INFINITY, INFINITY, 0, True)
            except SearchAborted:
                # The abort left moves on the board; undo them first.
                while len(board.move_stack) > root_ply:
                    board.pop()
                # Use the partial result only if this iteration already
                # found a move (the first move searched is the previous
                # best one, so anything that replaced it is better).
                if self._root_best is not None:
                    best_move, best_score = self._root_best
                    pv = self._extract_pv(board, best_move, depth)
                break

            completed_depth = depth
            best_move = self._root_best[0] if self._root_best else best_move
            best_score = score
            pv = self._extract_pv(board, best_move, depth)

            if on_info is not None:
                on_info(SearchInfo(depth, self._seldepth, score, self.nodes,
                                   self._elapsed_ms(), pv, self.tt.hashfull()))

            if len(legal_moves) == 1 and not limits.infinite and limits.depth is None:
                break  # only one move: no need to think
            if abs(score) > MATE_THRESHOLD and MATE_SCORE - abs(score) <= depth \
                    and not limits.infinite:
                break  # found a forced mate that the search has fully proven
            if self._soft_limit is not None and time.perf_counter() - self._start > self._soft_limit * 0.6:
                break  # the next iteration would very likely not finish

        return SearchResult(best_move, best_score, completed_depth, self.nodes,
                            self._elapsed_ms(), pv)

    # --- set-up ---------------------------------------------------------------

    def _prepare(self, board: chess.Board, limits: SearchLimits) -> None:
        self._stop = False
        self._start = time.perf_counter()
        self._soft_limit, self._hard_limit = allocate_time(limits, board.turn)
        self._node_limit = limits.nodes
        self.nodes = 0
        self._seldepth = 0
        self._killers: list[list[chess.Move | None]] = [[None, None] for _ in range(MAX_PLY + 64)]
        self._root_best: tuple[chess.Move, int] | None = None
        if self.tt.hashfull() > 900:
            self.tt.clear()
        # Age the history table so that old games/moves matter less.
        for side in self._history_table:
            for row in side:
                for i, value in enumerate(row):
                    if value:
                        row[i] = value // 8

        # Keys of all earlier positions of the game, used for repetition detection.
        replay = board.root()
        self._key_stack = [position_key(replay)]
        for move in board.move_stack:
            replay.push(move)
            self._key_stack.append(position_key(replay))
        self._key_stack.pop()  # the current position is pushed by the search itself

    def _elapsed_ms(self) -> int:
        return int((time.perf_counter() - self._start) * 1000)

    def _check_limits(self) -> None:
        if self._stop:
            raise SearchAborted
        if self._node_limit is not None and self.nodes >= self._node_limit:
            raise SearchAborted
        if self._hard_limit is not None and time.perf_counter() - self._start > self._hard_limit:
            raise SearchAborted

    # --- main search ----------------------------------------------------------

    def _is_repetition(self, key, halfmove_clock: int) -> bool:
        """True if the position occurred before since the last irreversible move.

        Inside the search a single repetition already counts as a draw:
        if repeating was good once, it will be good again.
        """
        stack = self._key_stack
        start = max(0, len(stack) - halfmove_clock)
        for i in range(len(stack) - 2, start - 1, -2):  # same side to move only
            if stack[i] == key:
                return True
        return False

    def _negamax(self, board: chess.Board, depth: int, alpha: int, beta: int,
                 ply: int, allow_null: bool) -> int:
        """Return the score of ``board`` from the side to move's point of view."""
        self.nodes += 1
        if self.nodes % _TIME_CHECK_INTERVAL == 0:
            self._check_limits()

        is_root = ply == 0
        key = position_key(board)

        if not is_root:
            if board.halfmove_clock >= 100 or is_insufficient_material(board) \
                    or self._is_repetition(key, board.halfmove_clock):
                return 0
            # Mate distance pruning: no line from here can be better than
            # mating right now, or worse than being mated right now.
            alpha = max(alpha, -MATE_SCORE + ply)
            beta = min(beta, MATE_SCORE - ply - 1)
            if alpha >= beta:
                return alpha
            if ply >= MAX_PLY:
                return self.evaluator.evaluate(board)

        in_check = board.is_check()
        if in_check:
            depth += 1  # check extension: never stop searching in check

        if depth <= 0:
            return self._quiescence(board, alpha, beta, ply)

        # Transposition table lookup.
        tt_move = None
        entry = self.tt.probe(key)
        is_pv_node = beta - alpha > 1
        if entry is not None:
            tt_move = entry.move
            if entry.depth >= depth and not is_root and not is_pv_node:
                tt_score = score_from_tt(entry.score, ply)
                if entry.bound == EXACT \
                        or (entry.bound == LOWER and tt_score >= beta) \
                        or (entry.bound == UPPER and tt_score <= alpha):
                    return tt_score

        # Null-move pruning: let the opponent move twice. If we are still
        # winning by a margin (score >= beta), the real position is surely
        # good enough too, and we can skip it. Not safe in check or in
        # pawn endgames (zugzwang), so those are excluded.
        if allow_null and not in_check and not is_pv_node and depth >= 3 \
                and self._has_non_pawn_material(board) \
                and self.evaluator.evaluate(board) >= beta:
            self._key_stack.append(key)
            board.push(chess.Move.null())
            try:
                score = -self._negamax(board, depth - 1 - _NULL_MOVE_REDUCTION,
                                       -beta, -beta + 1, ply + 1, False)
            finally:
                board.pop()
                self._key_stack.pop()
            if score >= beta and abs(score) < MATE_THRESHOLD:
                return beta

        moves = self._order_moves(board, list(board.legal_moves), tt_move, ply)
        if not moves:
            return -MATE_SCORE + ply if in_check else 0  # checkmate or stalemate

        original_alpha = alpha
        best_score = -INFINITY
        best_move = moves[0]

        self._key_stack.append(key)
        try:
            for index, move in enumerate(moves):
                is_quiet = not board.is_capture(move) and move.promotion is None
                board.push(move)
                gives_check = board.is_check()

                if index == 0:
                    score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1, True)
                else:
                    # Late move reductions: moves late in the ordering are
                    # rarely best, so search them shallower first.
                    reduction = 0
                    if depth >= 3 and index >= 3 and is_quiet and not in_check \
                            and not gives_check and move not in self._killers[ply]:
                        reduction = 1 if index < 8 else 2
                    # Principal variation search: prove with a cheap
                    # zero-width window that the move is worse than alpha.
                    score = -self._negamax(board, depth - 1 - reduction, -alpha - 1, -alpha,
                                           ply + 1, True)
                    if score > alpha and reduction:
                        score = -self._negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, True)
                    if alpha < score < beta:
                        score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1, True)
                board.pop()

                if score > best_score:
                    best_score = score
                    best_move = move
                    if is_root:
                        self._root_best = (move, score)
                if score > alpha:
                    alpha = score
                if alpha >= beta:
                    if is_quiet:
                        self._remember_quiet_cutoff(board.turn, move, depth, ply)
                    break
        finally:
            self._key_stack.pop()

        if best_score <= original_alpha:
            bound = UPPER
        elif best_score >= beta:
            bound = LOWER
        else:
            bound = EXACT
        self.tt.store(key, depth, score_to_tt(best_score, ply), bound, best_move)
        return best_score

    def _quiescence(self, board: chess.Board, alpha: int, beta: int, ply: int) -> int:
        """Search only captures (and promotions) until the position is quiet.

        Without this, the search would happily stop right after "QxP" and
        not notice that the queen is captured back on the next move (the
        so-called horizon effect).
        """
        self.nodes += 1
        if self.nodes % _TIME_CHECK_INTERVAL == 0:
            self._check_limits()
        self._seldepth = max(self._seldepth, ply)

        if ply >= MAX_PLY:
            return self.evaluator.evaluate(board)

        in_check = board.is_check()
        if in_check:
            # In check every legal reply must be considered, otherwise we
            # might miss a mate.
            moves = self._order_moves(board, list(board.legal_moves), None, ply)
            if not moves:
                return -MATE_SCORE + ply
            stand_pat = -INFINITY
        else:
            # "Stand pat": the side to move can usually do at least as
            # well as the static evaluation by making a quiet move.
            stand_pat = self.evaluator.evaluate(board)
            if stand_pat >= beta:
                return stand_pat
            alpha = max(alpha, stand_pat)
            tactical = list(board.generate_legal_captures())
            tactical += [m for m in board.generate_legal_moves(
                             board.pawns, chess.BB_RANK_1 | chess.BB_RANK_8)
                         if not board.is_capture(m)]
            moves = self._order_moves(board, tactical, None, ply)

        best_score = stand_pat
        for move in moves:
            if not in_check and move.promotion is None:
                # Delta pruning: even winning this piece for free would not
                # raise the score to alpha, so don't bother searching it.
                victim = board.piece_type_at(move.to_square) or chess.PAWN  # en passant
                if stand_pat + PIECE_VALUE[victim] + _DELTA_MARGIN < alpha:
                    continue
            board.push(move)
            score = -self._quiescence(board, -beta, -alpha, ply + 1)
            board.pop()
            if score > best_score:
                best_score = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
        return best_score

    # --- helpers --------------------------------------------------------------

    @staticmethod
    def _has_non_pawn_material(board: chess.Board) -> bool:
        own = board.occupied_co[board.turn]
        return bool(own & (board.knights | board.bishops | board.rooks | board.queens))

    def _order_moves(self, board: chess.Board, moves: list[chess.Move],
                     tt_move: chess.Move | None, ply: int) -> list[chess.Move]:
        """Sort moves so that the most promising ones are searched first.

        Good ordering is what makes alpha-beta fast: if the best move is
        searched first, most other moves are refuted immediately.
        """
        killers = self._killers[ply]
        history = self._history_table[board.turn]
        scored = []
        for move in moves:
            if move == tt_move:
                score = _TT_MOVE_SCORE
            elif board.is_capture(move):
                victim = board.piece_type_at(move.to_square) or chess.PAWN  # en passant
                attacker = board.piece_type_at(move.from_square)
                score = _CAPTURE_SCORE + 10 * PIECE_VALUE[victim] - PIECE_VALUE[attacker] // 10
            elif move.promotion is not None:
                score = _CAPTURE_SCORE + PIECE_VALUE[move.promotion]
            elif move == killers[0]:
                score = _KILLER_SCORES[0]
            elif move == killers[1]:
                score = _KILLER_SCORES[1]
            else:
                score = history[move.from_square][move.to_square]
            if move.promotion is not None and move.promotion != chess.QUEEN:
                score -= _CAPTURE_SCORE  # under-promotions are almost never best
            scored.append((score, move))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in scored]

    def _remember_quiet_cutoff(self, color: chess.Color, move: chess.Move,
                               depth: int, ply: int) -> None:
        """Update killer moves and history after a quiet move caused a cutoff."""
        killers = self._killers[ply]
        if killers[0] != move:
            killers[1] = killers[0]
            killers[0] = move
        self._history_table[color][move.from_square][move.to_square] += depth * depth

    def _extract_pv(self, board: chess.Board, first_move: chess.Move,
                    max_length: int) -> list[chess.Move]:
        """Follow the best moves stored in the TT to build the principal variation."""
        pv = [first_move]
        board = board.copy(stack=False)
        board.push(first_move)
        seen = {position_key(board)}
        while len(pv) < max_length:
            entry = self.tt.probe(position_key(board))
            if entry is None or entry.move is None or not board.is_legal(entry.move):
                break
            board.push(entry.move)
            key = position_key(board)
            if key in seen:
                pv.append(entry.move)
                break
            seen.add(key)
            pv.append(entry.move)
        return pv
