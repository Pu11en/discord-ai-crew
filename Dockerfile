# discord-ai-crew: the bot + the Deck page + Claude Code (Codex optional) in one image.
#
#   docker compose up -d --build        (see README, "Run with Docker")
FROM python:3.13-slim

ARG INSTALL_CODEX=0

# Node 22 (Deck page + the Claude Code / Codex CLIs) and uv (Python packages).
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=node:22-bookworm-slim /usr/local/lib/node_modules /usr/local/lib/node_modules
COPY --from=ghcr.io/astral-sh/uv:0.11.2 /uv /uvx /usr/local/bin/

RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
 && apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && npm install -g @anthropic-ai/claude-code \
 && if [ "$INSTALL_CODEX" = "1" ]; then npm install -g @openai/codex; fi \
 && npm cache clean --force \
 && useradd --create-home --uid 1000 crew \
 && mkdir -p /app /projects && chown crew:crew /app /projects

USER crew
WORKDIR /app
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    DECK_HOST=0.0.0.0 \
    CCDB_WORKING_DIR=/projects \
    CCDB_DECK_HOME=/home/crew/.local/state/discord-ai-crew/deck-home \
    CCDB_DECK_SERVER=/app/deck/server.mjs

# Dependencies first so code changes rebuild fast.
COPY --chown=crew:crew pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra api --extra images

COPY --chown=crew:crew . .
RUN uv sync --frozen --no-dev --extra api --extra images \
 && mkdir -p data \
 && uv run --no-sync python -c "import claude_discord.main, claude_discord.cli" \
 && node --check deck/server.mjs

EXPOSE 8793
CMD ["./scripts/start.sh"]
