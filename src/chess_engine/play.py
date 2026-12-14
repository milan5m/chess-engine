"""Play against the engine in the terminal."""

from __future__ import annotations

import chess

from .search import Searcher, SearchInfo, SearchLimits

_HELP = """Enter moves in SAN (e4, Nf3, O-O, exd5, e8=Q) or UCI (e2e4) notation.
Commands: undo, fen, help, quit"""


def render(board: chess.Board, perspective: chess.Color) -> str:
    """Draw the board with Unicode pieces, from ``perspective``'s side."""
    ranks = range(7, -1, -1) if perspective == chess.WHITE else range(8)
    files = range(8) if perspective == chess.WHITE else range(7, -1, -1)
    lines = []
    for rank in ranks:
        row = [str(rank + 1)]
        for file in files:
            piece = board.piece_at(chess.square(file, rank))
            row.append(piece.unicode_symbol() if piece else "·")
        lines.append(" ".join(row))
    lines.append("  " + " ".join("abcdefgh"[f] for f in files))
    return "\n".join(lines)


def parse_move(board: chess.Board, text: str) -> chess.Move | None:
    """Accept SAN or UCI input; return ``None`` if it is not a legal move."""
    for parser in (board.parse_san, board.parse_uci):
        try:
            return parser(text)
        except ValueError:
            continue
    return None


def play(human_color: chess.Color = chess.WHITE, think_time: float = 3.0) -> None:
    board = chess.Board()
    searcher = Searcher()
    print(_HELP)

    def show_info(info: SearchInfo) -> None:
        mate = info.mate_in
        score = f"mate {mate}" if mate is not None else f"{info.score / 100:+.2f}"
        print(f"  depth {info.depth:2d}  score {score:>7}  nodes {info.nodes:>8}  "
              f"pv {' '.join(m.uci() for m in info.pv[:6])}", flush=True)

    while not board.is_game_over(claim_draw=True):
        print()
        print(render(board, human_color))
        if board.turn == human_color:
            try:
                text = input("\nYour move: ").strip()
            except (EOFError, KeyboardInterrupt):
                text = "quit"
            if text in ("quit", "exit"):
                return
            if text == "help":
                print(_HELP)
                continue
            if text == "fen":
                print(board.fen())
                continue
            if text == "undo":
                if len(board.move_stack) >= 2:
                    board.pop()
                    board.pop()
                continue
            move = parse_move(board, text)
            if move is None:
                print("Illegal or unknown move. Type 'help' for help.")
                continue
            board.push(move)
        else:
            print("\nEngine is thinking...")
            result = searcher.search(board, SearchLimits(movetime=int(think_time * 1000)), show_info)
            print(f"Engine plays {board.san(result.best_move)}")
            board.push(result.best_move)

    print()
    print(render(board, human_color))
    outcome = board.outcome(claim_draw=True)
    print(f"\nGame over: {outcome.termination.name.lower()}, result {outcome.result()}")
