# MilanBot – a chess engine with a (soon) neural evaluation

[![tests](https://github.com/milan5m/chess-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/milan5m/chess-engine/actions/workflows/tests.yml)

A chess engine written from scratch in Python. It searches with its own
**alpha-beta search** and – in a later phase – evaluates positions with a
**neural network trained in PyTorch** on millions of positions from the
public [Lichess database](https://database.lichess.org/). It plays live as
**[Milan-Bot](https://lichess.org/@/Milan-Bot)** on Lichess and gets a real rating there.

> **Status:** Phase 1 (core engine) and phase 2 (Lichess bot) are done. See the [roadmap](#roadmap).
>
> **Play against it:** [challenge Milan-Bot on Lichess](https://lichess.org/?user=Milan-Bot#friend) (standard chess, 1+0 up to 30+0; it is online while its host is running).

## Highlights

| | |
|---|---|
| **Search** | Negamax alpha-beta with principal variation search, iterative deepening, quiescence search, null-move pruning, late move reductions, check extensions, mate-distance pruning |
| **Move ordering** | Transposition-table move, MVV-LVA captures, killer moves, history heuristic |
| **Evaluation** | Tapered material + piece-square tables (PeSTO), pluggable interface for the upcoming neural network |
| **Draw handling** | Repetition, 50-move rule, insufficient material, stalemate |
| **Time management** | Splits the remaining clock time and increment over the expected number of moves, with a soft and a hard limit and a safety buffer for network lag |
| **Lichess bot** | Own client for the [Lichess Bot API](https://lichess.org/api#tag/Bot): streams events, accepts or declines challenges by configurable rules, plays several games in parallel (one engine process per game), reconnects after network errors, optional matchmaking against other bots |
| **Interfaces** | [UCI protocol](https://backscattering.de/chess/uci/) (works with any chess GUI), terminal game, one-command server deployment with Docker |
| **Quality** | 123 automated tests, CI on every push, linting with ruff, engine-vs-engine match tool for measuring strength |

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/milan5m/chess-engine.git
cd chess-engine
pip install -e ".[dev]"

python -m chess_engine play            # play against the engine in the terminal
python -m chess_engine play --color black --time 5
python -m chess_engine                 # UCI mode, e.g. for Arena or Cute Chess
python -m chess_engine bench           # speed benchmark
pytest                                 # run the test suite
```

### Running the Lichess bot

1. Create a Lichess account for the bot (it must not have played any games),
   create an [API token](https://lichess.org/account/oauth/token) with the scope
   `bot:play` and [upgrade the account to a BOT account](https://lichess.org/api#tag/Bot/operation/botAccountUpgrade).
2. Start the bot. On Windows, simply double-click **`start-bot.bat`**; on
   macOS/Linux run `./start-bot.sh`. Both install the dependencies, ask for the
   token (hidden input, never stored) and start the bot with matchmaking.
   Or start it by hand:

```bash
export LICHESS_TOKEN=lip_...            # optional, otherwise the bot asks; never commit it
python -m chess_engine lichess                       # accept challenges
python -m chess_engine lichess --matchmaking         # also challenge other bots when idle
python -m chess_engine lichess --max-games 1 --log-file bot.log
```

While it runs, the computer is kept from going to sleep (Windows, macOS).
Press Ctrl+C once to stop after the running games, twice to stop immediately.

### Running the bot 24/7 on a server

The bot only plays while the program runs, so for a stable rating it lives
on a small always-on Linux server (1–2 CPU cores are enough). On a fresh
Ubuntu/Debian server, run as root:

```bash
curl -fsSL https://raw.githubusercontent.com/milan5m/chess-engine/main/deploy/setup.sh | bash
```

[`deploy/setup.sh`](deploy/setup.sh) installs Docker, downloads the code, asks once for the
token (stored only on the server) and starts the bot with matchmaking via
[`docker compose`](deploy/docker-compose.yml). It restarts automatically after
crashes and reboots. Useful commands:

```bash
docker logs -f milan-bot                    # watch the bot think and play
bash /opt/chess-engine/deploy/update.sh     # update to the latest version
```

On shutdown or update the bot declines new challenges and finishes its
running games first, so no game is lost on time.

Which challenges are accepted (variants, time controls, rated/casual,
humans/bots, number of parallel games) is configured in
[`lichess/config.py`](src/chess_engine/lichess/config.py).

A terminal game looks like this:

```
8 ♜ ♞ ♝ ♛ ♚ ♝ · ♜
7 ♟ ♟ ♟ ♟ · ♟ ♟ ♟
6 · · · · · ♞ · ·
5 · · · · ♟ · · ·
4 · · · · ♙ · · ·
3 · · · · · ♘ · ·
2 ♙ ♙ ♙ ♙ · ♙ ♙ ♙
1 ♖ ♘ ♗ ♕ ♔ ♗ · ♖
  a b c d e f g h

Your move: Nxe5
```

## How it works

A chess engine has two jobs: **look ahead** (search) and **judge a position**
(evaluation).

### Search

The engine builds a tree of possible moves and counter-moves. Since the tree
grows exponentially (≈35 moves per position), the important part is to
*not* look at most of it:

1. **Alpha-beta pruning** skips moves that cannot change the result: once a
   move is refuted, it is not necessary to find out *how badly* it loses.
   With perfect move ordering this searches ≈√N instead of N positions.
2. **Move ordering** makes alpha-beta efficient: captures of valuable pieces
   first, then "killer moves" that were good in sibling positions, then moves
   that were often good earlier (history heuristic).
3. **Iterative deepening** searches depth 1, 2, 3, … until the time is used
   up. This sounds wasteful but is faster overall, because every iteration
   fills the **transposition table**, a cache of already analysed positions
   and their best moves, which makes the next iteration's ordering nearly perfect.
4. **Quiescence search** continues with captures at the end of the main
   search, so the engine never stops calculating in the middle of an exchange.
5. **Null-move pruning** and **late move reductions** spend less effort on
   moves that are very likely bad, which roughly doubles the reachable depth.

### Evaluation

Currently a classical evaluation: material plus a bonus or penalty for every
piece depending on its square (e.g. knights in the centre, king safe in the
corner during the middlegame but active in the endgame). The engine blends
middlegame and endgame values depending on how much material is left.

In phase 4 this will be replaced by a neural network. The search only
depends on a tiny interface, so swapping it is a one-line change:

```python
class Evaluator(Protocol):
    def evaluate(self, board: chess.Board) -> int:  # centipawns, side to move
        ...
```

### Code structure

```
src/chess_engine/
├── evaluation.py     # material + piece-square tables, Evaluator interface
├── search.py         # alpha-beta search, move ordering, time management
├── transposition.py  # transposition table and mate-score handling
├── uci.py            # UCI protocol (runs the search in a background thread)
├── play.py           # play in the terminal
├── __main__.py       # command line: uci / play / bench / lichess
└── lichess/
    ├── client.py     # Lichess Bot API (HTTP + NDJSON streams, retries)
    ├── config.py     # bot settings and challenge rules
    ├── game.py       # plays one game through a UCI engine process
    ├── bot.py        # event loop, challenge handling, matchmaking
    └── runner.py     # command line start: token prompt, signals, keep-awake
tests/                # unit and integration tests (pytest)
tools/match.py        # engine-vs-engine matches with Elo estimate
```

Move generation and board representation come from the excellent
[python-chess](https://github.com/niklasf/python-chess) library; everything
that decides *which* move to play is implemented in this repository.

## Strength

Measured with [`tools/match.py`](tools/match.py) against Stockfish 16 with
reduced strength (`UCI_LimitStrength`), 20 s + 0.2 s per game, 12 different
openings played with both colors, on one CPU core per engine:

| Opponent | Games | Result (W / D / L) | Score | Elo difference |
|---|---|---|---|---|
| Stockfish, `UCI_Elo=1320` | 4 | 4 / 0 / 0 | 100 % | clearly stronger |
| Stockfish, `UCI_Elo=1800` | 24 | 10 / 5 / 9 | 52 % | +14 ± 133 |

So the classical version plays at roughly **1800 Elo on Stockfish's scale**
(about 50,000 positions per second, search depth 7–9 in a few seconds).
Stockfish's Elo scale is not the same as a Lichess rating; the real Lichess
rating will be known once the bot plays there (phase 2).

```bash
python tools/match.py --engine1 "python -m chess_engine" \
    --engine2 stockfish --option2 UCI_LimitStrength=true --option2 UCI_Elo=1800 \
    --games 24 --tc 20+0.2 --concurrency 4
```

## Roadmap

- [x] **Phase 1 – Core engine:** search, evaluation, transposition table, UCI, tests
- [x] **Phase 2 – Lichess bot:** accept challenges and play live as Milan-Bot
- [ ] **Phase 3 – Data:** download and preprocess millions of evaluated positions from the Lichess database
- [ ] **Phase 4 – Neural network:** train an evaluation network with PyTorch (CPU only), measure each new version against the previous one
- [ ] **Phase 5 – Presentation:** training curves, rating history, demo

## Credits

* Piece-square tables: PeSTO by Ronald Friederich
* Board representation and move generation: [python-chess](https://github.com/niklasf/python-chess)
* Search techniques: the [Chess Programming Wiki](https://www.chessprogramming.org/)

## License

MIT
