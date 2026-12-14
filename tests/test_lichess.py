"""Tests for the Lichess bot. A fake client replaces the real API."""

import json
import threading

import chess
import chess.engine
import pytest

from chess_engine.lichess import BotConfig, LichessBot, LichessClient, LichessError, decline_reason
from chess_engine.lichess.game import GameHandler, board_from_state, clock_limit


def make_challenge(**overrides) -> dict:
    challenge = {
        "id": "abc123",
        "challenger": {"id": "someone", "name": "Someone", "rating": 1600},
        "variant": {"key": "standard"},
        "rated": True,
        "speed": "blitz",
        "timeControl": {"type": "clock", "limit": 180, "increment": 2, "show": "3+2"},
    }
    challenge.update(overrides)
    return challenge


# --- challenge rules ------------------------------------------------------------------

class TestDeclineReason:
    config = BotConfig()

    def test_accepts_normal_blitz_game(self):
        assert decline_reason(make_challenge(), self.config, active_games=0) is None

    def test_declines_when_busy(self):
        assert decline_reason(make_challenge(), self.config, active_games=2) == "later"

    def test_declines_variants(self):
        challenge = make_challenge(variant={"key": "atomic"})
        assert decline_reason(challenge, self.config, 0) == "variant"

    def test_declines_correspondence(self):
        challenge = make_challenge(speed="correspondence",
                                   timeControl={"type": "correspondence", "daysPerTurn": 3})
        assert decline_reason(challenge, self.config, 0) == "timeControl"

    def test_declines_hyperbullet(self):
        challenge = make_challenge(speed="ultraBullet",
                                   timeControl={"type": "clock", "limit": 15, "increment": 0})
        assert decline_reason(challenge, self.config, 0) == "timeControl"
        challenge = make_challenge(speed="bullet",
                                   timeControl={"type": "clock", "limit": 15, "increment": 0})
        assert decline_reason(challenge, self.config, 0) == "tooFast"

    def test_declines_very_long_games(self):
        challenge = make_challenge(speed="classical",
                                   timeControl={"type": "clock", "limit": 3600, "increment": 0})
        assert decline_reason(challenge, self.config, 0) == "tooSlow"

    def test_rated_and_bot_preferences(self):
        config = BotConfig(accept_rated=False, accept_bots=False)
        assert decline_reason(make_challenge(), config, 0) == "casual"
        bot_challenge = make_challenge(rated=False, challenger={"id": "b", "title": "BOT"})
        assert decline_reason(bot_challenge, config, 0) == "noBot"


# --- game helpers ----------------------------------------------------------------------

def test_board_from_state():
    board = board_from_state("startpos", "e2e4 e7e5 g1f3")
    assert board.fen() == "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    fen = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
    assert board_from_state(fen, "d1d8").is_checkmate()


def test_clock_limit_converts_milliseconds():
    limit = clock_limit({"wtime": 180000, "btime": 90000, "winc": 2000, "binc": 0})
    assert (limit.white_clock, limit.black_clock, limit.white_inc, limit.black_inc) == (180, 90, 2, 0)


# --- fakes ------------------------------------------------------------------------------

class FakeClient:
    """Records every call the bot makes instead of talking to Lichess."""

    def __init__(self, game_events=None):
        self.calls = []
        self.game_events = game_events or []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args))
        return record

    def stream_game(self, game_id):
        return iter(self.game_events)

    def get_account(self):
        return {"id": "milan-bot", "username": "Milan-Bot", "title": "BOT", "perfs": {}}


class FakeEngine:
    def __init__(self):
        self.positions = []

    def play(self, board, limit, **kwargs):
        self.positions.append(board.fen())
        move = next(iter(board.legal_moves))
        return chess.engine.PlayResult(move, None, info={})


def game_full(moves="", white_id="milan-bot", status="started"):
    return {
        "type": "gameFull", "id": "game1", "initialFen": "startpos",
        "white": {"id": white_id, "name": "W", "rating": 1500},
        "black": {"id": "opponent" if white_id == "milan-bot" else "milan-bot", "name": "B"},
        "state": {"type": "gameState", "moves": moves, "wtime": 60000, "btime": 60000,
                  "winc": 0, "binc": 0, "status": status},
    }


# --- game handler ------------------------------------------------------------------------

def test_plays_a_move_when_it_is_our_turn():
    client, engine = FakeClient(), FakeEngine()
    handler = GameHandler(client, "game1", "milan-bot", BotConfig())
    handler.handle_event(game_full(), engine)
    moves = [args for name, args in client.calls if name == "make_move"]
    assert len(moves) == 1
    assert chess.Move.from_uci(moves[0][1]) in chess.Board().legal_moves
    assert any(name == "send_chat" for name, _ in client.calls)  # greeting


def test_waits_when_it_is_the_opponents_turn():
    client, engine = FakeClient(), FakeEngine()
    handler = GameHandler(client, "game1", "milan-bot", BotConfig())
    handler.handle_event(game_full(white_id="opponent"), engine)  # we are black, white to move
    assert engine.positions == []
    handler.handle_event({"type": "gameState", "moves": "e2e4", "wtime": 60000, "btime": 60000,
                          "winc": 0, "binc": 0, "status": "started"}, engine)
    assert len(engine.positions) == 1


def test_does_not_move_twice_in_the_same_position():
    client, engine = FakeClient(), FakeEngine()
    handler = GameHandler(client, "game1", "milan-bot", BotConfig())
    handler.handle_event(game_full(), engine)
    handler.handle_event(game_full(), engine)  # e.g. stream reconnect before our move arrived
    assert len(engine.positions) == 1


def test_stops_when_game_is_over():
    client, engine = FakeClient(), FakeEngine()
    handler = GameHandler(client, "game1", "milan-bot", BotConfig())
    handler.handle_event(game_full(moves="e2e4", status="resign"), engine)
    assert handler._finished
    assert engine.positions == []


# --- bot event loop -----------------------------------------------------------------------

@pytest.fixture
def bot():
    bot = LichessBot(FakeClient(), BotConfig())
    bot.account = bot.client.get_account()
    return bot


def test_bot_accepts_and_declines_challenges(bot):
    bot.handle_event({"type": "challenge", "challenge": make_challenge(id="good")})
    bot.handle_event({"type": "challenge", "challenge": make_challenge(id="bad",
                                                                       variant={"key": "chess960"})})
    assert ("accept_challenge", ("good",)) in bot.client.calls
    assert ("decline_challenge", ("bad", "variant")) in bot.client.calls


def test_bot_ignores_its_own_challenges(bot):
    challenge = make_challenge(challenger={"id": "milan-bot", "name": "Milan-Bot"})
    bot.handle_event({"type": "challenge", "challenge": challenge})
    assert bot.client.calls == []


def test_bot_starts_each_game_only_once(bot, monkeypatch):
    started = []
    blocker = threading.Event()
    monkeypatch.setattr(GameHandler, "run", lambda self: (started.append(self.game_id), blocker.wait(2)))
    event = {"type": "gameStart", "game": {"gameId": "g1", "id": "g1"}}
    bot.handle_event(event)
    bot.handle_event(event)
    assert bot.active_games() == 1
    blocker.set()
    assert started == ["g1"]


# --- HTTP client ----------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status_code=200, lines=(), body=None):
        self.status_code = status_code
        self._lines = lines
        self._body = body
        self.text = json.dumps(body)

    def iter_lines(self):
        return iter(self._lines)

    def json(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSession:
    def __init__(self, responses):
        self.headers = {}
        self.responses = list(responses)
        self.requests = []

    def request(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs))
        return self.responses.pop(0)


def test_client_parses_ndjson_and_skips_keep_alives():
    lines = [b'{"type": "gameStart", "game": {"id": "x"}}', b"", b'{"type": "gameFinish"}']
    client = LichessClient("token", session=FakeSession([FakeResponse(lines=lines)]))
    events = list(client.stream_events())
    assert [e["type"] for e in events] == ["gameStart", "gameFinish"]


def test_client_sends_token_and_retries_server_errors(monkeypatch):
    monkeypatch.setattr("chess_engine.lichess.client.time.sleep", lambda s: None)
    session = FakeSession([FakeResponse(502), FakeResponse(200, body={"id": "milan-bot"})])
    client = LichessClient("secret", session=session)
    assert client.get_account() == {"id": "milan-bot"}
    assert session.headers["Authorization"] == "Bearer secret"
    assert len(session.requests) == 2


def test_client_raises_on_client_errors():
    client = LichessClient("token", session=FakeSession([FakeResponse(404, body={"error": "x"})]))
    with pytest.raises(LichessError):
        client.make_move("game1", "e2e4")


def test_shutdown_declines_new_challenges(bot):
    bot.shutdown()
    assert bot.stopping
    bot.handle_event({"type": "challenge", "challenge": make_challenge(id="late")})
    assert ("decline_challenge", ("late", "later")) in bot.client.calls


def test_run_waits_for_running_games_before_exiting(bot, monkeypatch):
    finished = threading.Event()
    monkeypatch.setattr(GameHandler, "run", lambda self: finished.wait(5))
    monkeypatch.setattr(FakeClient, "stream_events", lambda self: iter(()), raising=False)
    monkeypatch.setattr("chess_engine.lichess.bot.time.sleep", lambda s: finished.wait(0.05))
    bot.handle_event({"type": "gameStart", "game": {"gameId": "g1"}})
    bot.shutdown()
    runner = threading.Thread(target=bot.run)
    runner.start()
    runner.join(0.5)
    assert runner.is_alive()          # still waiting for the game
    finished.set()
    runner.join(2)
    assert not runner.is_alive()      # exits once the game is over


def test_token_from_environment(monkeypatch):
    from chess_engine.lichess.runner import get_token
    monkeypatch.setenv("LICHESS_TOKEN", " lip_abc \n")
    assert get_token() == "lip_abc"


def test_missing_token_without_terminal_fails_clearly(monkeypatch):
    from chess_engine.lichess.runner import get_token
    monkeypatch.delenv("LICHESS_TOKEN", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit, match="LICHESS_TOKEN"):
        get_token()
