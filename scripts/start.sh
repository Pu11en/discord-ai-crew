#!/usr/bin/env bash
# Start discord-ai-crew: the Deck page (in the background) and then the bot.
#
#   ./scripts/start.sh            start both (Ctrl+C stops the bot; the Deck keeps running)
#   ./scripts/start.sh --deck     start only the Deck
#   ./scripts/start.sh --bot      start only the bot
#
# Settings come from .env (run ./setup.sh first). In Docker, DECK_HOST=0.0.0.0 makes
# the Deck reachable from outside the container.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

if [ ! -f .env ]; then
  echo "No .env yet. Run ./setup.sh first (or copy .env.example to .env and fill it in)." >&2
  exit 1
fi
# Read .env without overriding settings already given (Docker sets some itself).
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ''|\#*) continue ;; esac
  key="${line%%=*}"; val="${line#*=}"
  [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
  val="${val%\"}"; val="${val#\"}"
  if [ -z "${!key+x}" ]; then export "$key=$val"; fi
done < .env

what="${1:-all}"

start_deck() {
  if ! command -v node >/dev/null 2>&1; then
    echo "Node.js not found, so the Deck page is not started (the bot still works)." >&2
    return 0
  fi
  local home="${CCDB_DECK_HOME:-$HOME/.local/state/discord-ai-crew/deck-home}"
  local port
  port="$(printf '%s' "${CCDB_DECK_URL:-http://localhost:8793/}" | sed -E 's#.*:([0-9]+).*#\1#')"
  [[ "$port" =~ ^[0-9]+$ ]] || port=8793
  mkdir -p "$home"
  local host_args=()
  [ -n "${DECK_HOST:-}" ] && host_args=(--host "$DECK_HOST")
  if node -e 'fetch(`http://127.0.0.1:${process.argv[1]}/projects`).then((r) => process.exit(r.ok ? 0 : 1), () => process.exit(1))' "$port"; then
    echo "Deck already running: http://localhost:$port/"
  elif [ "$what" = "--deck" ] && [ -n "${DECK_FOREGROUND:-}" ]; then
    exec env GRILL_HOME="$home" node deck/server.mjs serve --deck --port "$port" "${host_args[@]}"
  else
    GRILL_HOME="$home" node deck/server.mjs serve --deck --port "$port" "${host_args[@]}" --detach >/dev/null
    echo "Deck started: http://localhost:$port/"
  fi
}

case "$what" in
  --deck) start_deck ;;
  --bot) exec uv run --no-sync ccdb start ;;
  all) start_deck; exec uv run --no-sync ccdb start ;;
  *) echo "Unknown option: $what (use --deck or --bot)" >&2; exit 2 ;;
esac
