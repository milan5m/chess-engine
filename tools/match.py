"""Play a match between two UCI engines and estimate the Elo difference.

Used to measure progress: new version vs. old version, or the engine vs.
Stockfish with a limited playing strength. Each opening is played twice
with swapped colors, so neither side profits from a lucky opening.

Example (engine vs. Stockfish limited to 1500 Elo, 10 s + 0.1 s per move)::

    python tools/match.py \\
        --engine1 "python -m chess_engine" \\
        --engine2 stockfish --option2 UCI_LimitStrength=true --option2 UCI_Elo=1500 \\
        --games 40 --tc 10+0.1 --concurrency 2
"""

from __future__ import annotations

import argparse
import math
import shlex
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import chess
import chess.engine
import chess.pgn

# Short, balanced openings (after 2-4 moves) to make the games varied.
OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6",          # Open game
    "e2e4 c7c5 g1f3 d7d6",          # Sicilian
    "e2e4 e7e6 d2d4 d7d5",          # French
    "e2e4 c7c6 d2d4 d7d5",          # Caro-Kann
    "d2d4 d7d5 c2c4 e7e6",          # Queen's Gambit Declined
    "d2d4 g8f6 c2c4 g7g6",          # King's Indian
    "d2d4 g8f6 c2c4 e7e6",          # Nimzo/Queen's Indian complex
    "c2c4 e7e5 b1c3 g8f6",          # English
    "g1f3 d7d5 g2g3 g8f6",          # Reti
    "e2e4 d7d5 e4d5 d8d5",          # Scandinavian
    "e2e4 e7e5 f1c4 g8f6",          # Bishop's opening
    "d2d4 d7d5 c1f4 g8f6",          # London
]


@dataclass
class GameResult:
    opening: str
    engine1_white: bool
    result: str          # "1-0", "0-1", "1/2-1/2"
    pgn: str

    @property
    def engine1_points(self) -> float:
        if self.result == "1/2-1/2":
            return 0.5
        white_won = self.result == "1-0"
        return 1.0 if white_won == self.engine1_white else 0.0


def parse_options(pairs: list[str]) -> dict[str, str]:
    options = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        options[name] = value
    return options


def play_game(cmd1: str, opts1: dict, cmd2: str, opts2: dict, opening: str,
              engine1_white: bool, base: float, inc: float) -> GameResult:
    engines = [chess.engine.SimpleEngine.popen_uci(shlex.split(cmd)) for cmd in (cmd1, cmd2)]
    try:
        for engine, opts in zip(engines, (opts1, opts2), strict=True):
            if opts:
                engine.configure(opts)
        white, black = (engines[0], engines[1]) if engine1_white else (engines[1], engines[0])

        board = chess.Board()
        for move in opening.split():
            board.push_uci(move)
        clocks = {chess.WHITE: base, chess.BLACK: base}

        result_str, termination = None, "normal"
        while not board.is_game_over(claim_draw=True):
            engine = white if board.turn == chess.WHITE else black
            limit = chess.engine.Limit(white_clock=clocks[chess.WHITE], black_clock=clocks[chess.BLACK],
                                       white_inc=inc, black_inc=inc)
            start = time.perf_counter()
            result = engine.play(board, limit)
            clocks[board.turn] -= time.perf_counter() - start
            if clocks[board.turn] < 0:  # lost on time
                result_str = "0-1" if board.turn == chess.WHITE else "1-0"
                termination = "time forfeit"
                break
            clocks[board.turn] += inc
            board.push(result.move)
        if result_str is None:
            result_str = board.outcome(claim_draw=True).result()
    finally:
        for engine in engines:
            engine.quit()

    game = chess.pgn.Game.from_board(board)
    game.headers["White"] = cmd1 if engine1_white else cmd2
    game.headers["Black"] = cmd2 if engine1_white else cmd1
    game.headers["Result"] = result_str
    game.headers["Termination"] = termination
    return GameResult(opening, engine1_white, result_str, str(game))


def elo_difference(score: float) -> float:
    """Elo difference that corresponds to an expected score (0..1)."""
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / score - 1)


def elo_error_margin(points: list[float]) -> float:
    """Approximate 95% confidence interval (+/-) of the Elo difference."""
    n = len(points)
    mean = sum(points) / n
    variance = sum((p - mean) ** 2 for p in points) / max(1, n - 1)
    stderr = math.sqrt(variance / n)
    return (elo_difference(min(mean + 1.96 * stderr, 0.999))
            - elo_difference(max(mean - 1.96 * stderr, 0.001))) / 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine1", required=True, help="command of the first engine")
    parser.add_argument("--engine2", required=True, help="command of the second engine")
    parser.add_argument("--option1", action="append", default=[], help="UCI option NAME=VALUE")
    parser.add_argument("--option2", action="append", default=[], help="UCI option NAME=VALUE")
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--tc", default="10+0.1", help="time control: seconds+increment")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--pgn", help="save all games to this PGN file")
    args = parser.parse_args()

    base, _, inc = args.tc.partition("+")
    base, inc = float(base), float(inc or 0)
    opts1, opts2 = parse_options(args.option1), parse_options(args.option2)

    jobs = []
    for i in range(args.games):
        opening = OPENINGS[(i // 2) % len(OPENINGS)]
        jobs.append((args.engine1, opts1, args.engine2, opts2, opening, i % 2 == 0, base, inc))

    results: list[GameResult] = []
    with ProcessPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(play_game, *job) for job in jobs]
        for future in as_completed(futures):
            game = future.result()
            results.append(game)
            points = sum(r.engine1_points for r in results)
            print(f"game {len(results):3d}/{args.games}: {game.result:7}  "
                  f"engine1 {'white' if game.engine1_white else 'black'}  "
                  f"score {points:.1f}/{len(results)}", flush=True)

    points = [r.engine1_points for r in results]
    wins, draws = points.count(1.0), points.count(0.5)
    losses = len(points) - wins - draws
    score = sum(points) / len(points)
    print(f"\nengine1: +{wins} ={draws} -{losses}  score {score:.1%}  "
          f"Elo difference {elo_difference(score):+.0f} +/- {elo_error_margin(points):.0f}")

    if args.pgn:
        with open(args.pgn, "w", encoding="utf-8") as file:
            file.write("\n\n".join(r.pgn for r in results) + "\n")


if __name__ == "__main__":
    main()
