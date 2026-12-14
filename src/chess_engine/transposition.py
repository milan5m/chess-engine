"""Transposition table (TT).

Many move orders lead to the same position ("transpositions"). The TT
remembers what the search already found out about a position, so that

* positions are not searched twice at the same depth, and
* the best move from an earlier search is tried first next time, which
  makes alpha-beta cut off much earlier (better move ordering).
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import chess

# Mate scores are encoded as MATE - plies_to_mate, so faster mates score higher.
MATE_SCORE = 100_000
MATE_THRESHOLD = MATE_SCORE - 1_000

# Bound types: is the stored score exact, or only a lower/upper bound?
EXACT = 0
LOWER = 1  # fail-high: real score >= stored score
UPPER = 2  # fail-low:  real score <= stored score

# Rough memory footprint of one entry in CPython (key tuple + entry + dict slot).
_BYTES_PER_ENTRY = 400


@dataclass(slots=True)
class TTEntry:
    depth: int
    score: int
    bound: int
    move: chess.Move | None


def position_key(board: chess.Board) -> Hashable:
    """Return a hashable key that identifies a position.

    python-chess' ``_transposition_key`` is a tuple of bitboards plus side
    to move, castling rights and en-passant square. It is ~15x faster than
    computing a full Zobrist hash in Python and, used as a dict key, has
    no hash collisions at all.
    """
    return board._transposition_key()


def score_to_tt(score: int, ply: int) -> int:
    """Store mate scores relative to the current node instead of the root."""
    if score > MATE_THRESHOLD:
        return score + ply
    if score < -MATE_THRESHOLD:
        return score - ply
    return score


def score_from_tt(score: int, ply: int) -> int:
    """Inverse of :func:`score_to_tt`."""
    if score > MATE_THRESHOLD:
        return score - ply
    if score < -MATE_THRESHOLD:
        return score + ply
    return score


class TranspositionTable:
    """A size-limited dictionary from position key to :class:`TTEntry`."""

    def __init__(self, size_mb: int = 128) -> None:
        self.resize(size_mb)

    def resize(self, size_mb: int) -> None:
        self.max_entries = max(1_000, size_mb * 1024 * 1024 // _BYTES_PER_ENTRY)
        self._table: dict[Hashable, TTEntry] = {}

    def clear(self) -> None:
        self._table.clear()

    def __len__(self) -> int:
        return len(self._table)

    def probe(self, key: Hashable) -> TTEntry | None:
        return self._table.get(key)

    def store(self, key: Hashable, depth: int, score: int, bound: int,
              move: chess.Move | None) -> None:
        old = self._table.get(key)
        if old is None:
            if len(self._table) >= self.max_entries:
                return  # table full: keep the (older, usually deeper) entries
        elif depth < old.depth and bound != EXACT:
            # Prefer deeper information, but always keep the best move.
            if move is not None and old.move is None:
                old.move = move
            return
        self._table[key] = TTEntry(depth, score, bound, move)

    def hashfull(self) -> int:
        """Fill level in permille, as reported to UCI GUIs."""
        return min(1000, len(self._table) * 1000 // self.max_entries)
