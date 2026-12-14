# Runs the Lichess bot. Build and start with:
#   docker build -t milan-bot .
#   docker run -d --restart unless-stopped -e LICHESS_TOKEN=... milan-bot
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

CMD ["python", "-m", "chess_engine", "lichess", "--matchmaking"]
