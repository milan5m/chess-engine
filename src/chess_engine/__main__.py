"""Command line entry point.

    python -m chess_engine              # UCI mode (for GUIs and lichess-bot)
    python -m chess_engine play         # play against the engine in the terminal
    python -m chess_engine bench        # fixed-depth benchmark (speed check)
    python -m chess_engine lichess      # play on lichess.org as a bot (needs LICHESS_TOKEN)
"""

from __future__ import annotations

import argparse
import time

import chess

from .search import Searcher, SearchLimits

# A few varied positions (opening, middlegame, endgame) for benchmarking.
BENCH_POSITIONS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 8",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
]


def bench(depth: int) -> None:
    searcher = Searcher()
    total_nodes = 0
    start = time.perf_counter()
    for fen in BENCH_POSITIONS:
        searcher.new_game()
        result = searcher.search(chess.Board(fen), SearchLimits(depth=depth))
        total_nodes += result.nodes
        print(f"{result.best_move.uci():6} score {result.score:6}  nodes {result.nodes:8}  {fen}")
    elapsed = time.perf_counter() - start
    print(f"\nTotal: {total_nodes} nodes in {elapsed:.2f}s = {int(total_nodes / elapsed)} nodes/s")


def run_lichess(args: argparse.Namespace) -> None:
    import logging
    import os
    import signal

    from .lichess import BotConfig, LichessBot, LichessClient

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)-7s %(message)s")
    logging.getLogger("chess.engine").setLevel(logging.WARNING)

    token = os.environ.get("LICHESS_TOKEN")
    if not token:
        raise SystemExit("Set the environment variable LICHESS_TOKEN to the bot's API token "
                         "(scope bot:play): https://lichess.org/account/oauth/token")
    config = BotConfig(max_games=args.max_games, matchmaking=args.matchmaking)
    bot = LichessBot(LichessClient(token), config)

    # First Ctrl+C / SIGTERM (e.g. "docker stop"): finish running games.
    # A second one exits immediately.
    def on_signal(signum: int, _frame: object) -> None:
        if bot.stopping:
            raise SystemExit(1)
        bot.shutdown()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    bot.run()


def main() -> None:
    parser = argparse.ArgumentParser(prog="chess_engine", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("uci", help="run the UCI protocol on stdin/stdout (default)")
    play_parser = sub.add_parser("play", help="play a game in the terminal")
    play_parser.add_argument("--color", choices=["white", "black"], default="white",
                             help="your color (default: white)")
    play_parser.add_argument("--time", type=float, default=3.0,
                             help="engine thinking time per move in seconds (default: 3)")
    bench_parser = sub.add_parser("bench", help="search benchmark positions to a fixed depth")
    bench_parser.add_argument("--depth", type=int, default=6)
    lichess_parser = sub.add_parser("lichess", help="play on lichess.org as a bot")
    lichess_parser.add_argument("--max-games", type=int, default=2,
                                help="number of games to play at the same time (default: 2)")
    lichess_parser.add_argument("--matchmaking", action="store_true",
                                help="challenge other online bots when idle")
    lichess_parser.add_argument("--log-file", help="also write the log to this file")
    args = parser.parse_args()

    if args.command == "play":
        from .play import play
        color = chess.WHITE if args.color == "white" else chess.BLACK
        play(color, args.time)
    elif args.command == "bench":
        bench(args.depth)
    elif args.command == "lichess":
        run_lichess(args)
    else:
        from .uci import main as uci_main
        uci_main()


if __name__ == "__main__":
    main()
