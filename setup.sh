#!/usr/bin/env bash
# discord-ai-crew one-step setup.
#
#   ./setup.sh             check tools, ask a few questions, write .env, start the bot
#   ./setup.sh --check     only check the tools you need (changes nothing)
#   ./setup.sh --no-start  do everything except starting the bot
#
# Safe to run again: it keeps your existing .env unless you say otherwise.
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"
ROOT="$PWD"

CHECK_ONLY=0
NO_START=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    --no-start) NO_START=1 ;;
    -h|--help) sed -n 2,9p "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (try --help)"; exit 2 ;;
  esac
done

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m✗\033[0m %s\n' "$*"; }

ask() { # ask "Question" default -> echoes answer
  local q="$1" def="${2:-}" a=""
  if [ -n "$def" ]; then printf '%s [%s]: ' "$q" "$def" >&2; else printf '%s: ' "$q" >&2; fi
  IFS= read -r a || { echo >&2; echo "Setup stopped (no input)." >&2; exit 1; }
  echo "${a:-$def}"
}

yes_no() { # yes_no "Question" Y|N
  local a; a="$(ask "$1 (y/n)" "$2")"
  case "$a" in [Yy]*) return 0 ;; *) return 1 ;; esac
}

# ── 1. Tools ────────────────────────────────────────────────────────
bold "1/5  Checking your computer"
missing=0

if command -v uv >/dev/null 2>&1; then
  ok "uv $(uv --version | awk '{print $2}') (installs Python and the bot's packages)"
else
  bad "uv is missing (it installs Python and the bot's packages for you)"
  if [ "$CHECK_ONLY" = 0 ] && yes_no "  Install uv now from astral.sh?" Y; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null 2>&1 && ok "uv installed" || { bad "uv still not found; open a new terminal and run ./setup.sh again"; exit 1; }
  else
    echo "    Install it: https://docs.astral.sh/uv/getting-started/installation/"; missing=1
  fi
fi

PY_OK=0
if command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
  ok "Python $(python3 -c 'import platform; print(platform.python_version())')"; PY_OK=1
else
  warn "Python 3.12+ not found on PATH (fine: uv downloads its own copy)"
fi

if command -v node >/dev/null 2>&1 && node -e 'process.exit(+process.versions.node.split(".")[0] >= 20 ? 0 : 1)'; then
  ok "Node $(node --version) (runs the Deck question page)"
else
  bad "Node.js 20+ is missing (needed for the Deck page and to install Claude Code)"
  echo "    Install it: https://nodejs.org (LTS)"; missing=1
fi

HAVE_CLAUDE=0; HAVE_CODEX=0
if command -v claude >/dev/null 2>&1; then ok "Claude Code CLI ($(claude --version 2>/dev/null | head -1))"; HAVE_CLAUDE=1
else warn "Claude Code CLI not found (install: npm install -g @anthropic-ai/claude-code, then run 'claude' once to log in)"; fi
if command -v codex >/dev/null 2>&1; then ok "Codex CLI (optional)"; HAVE_CODEX=1
else echo "  - Codex CLI not installed (optional: npm install -g @openai/codex)"; fi
if [ "$HAVE_CLAUDE" = 0 ] && [ "$HAVE_CODEX" = 0 ]; then
  bad "You need Claude Code (recommended) or Codex for the AI part"; missing=1
fi

if [ "$CHECK_ONLY" = 1 ]; then
  [ "$missing" = 0 ] && { echo; bold "All set. Run ./setup.sh to continue."; exit 0; } || { echo; bold "Install the missing items above, then run ./setup.sh again."; exit 1; }
fi
if [ "$missing" = 1 ]; then
  echo; bold "Install the missing items above, then run ./setup.sh again."; exit 1
fi

# ── 2. Packages ─────────────────────────────────────────────────────
bold "2/5  Installing the bot's packages (first time takes a minute)"
uv sync --frozen --no-dev --extra api --extra images -q
ok "packages installed in .venv"

# ── 3. Settings ─────────────────────────────────────────────────────
bold "3/5  Your settings"
WRITE_ENV=1
if [ -f .env ]; then
  if yes_no "  You already have a .env. Keep it?" Y; then WRITE_ENV=0; ok "keeping your .env"; fi
fi

if [ "$WRITE_ENV" = 1 ]; then
  echo "  Need help finding these? See README.md, section 'Make your Discord bot'."
  TOKEN="${DISCORD_BOT_TOKEN:-}"
  while [ -z "$TOKEN" ]; do
    printf 'Discord bot token (hidden while you paste): ' >&2
    IFS= read -rs TOKEN || { echo >&2; echo "Setup stopped (no input)." >&2; exit 1; }
    echo >&2
    [ -z "$TOKEN" ] && continue
    if NAME="$(TOKEN="$TOKEN" uv run --no-sync python -c '
import asyncio, os, sys
from claude_discord.cli import validate_token
name = asyncio.run(validate_token(os.environ["TOKEN"]))
print(name or ""); sys.exit(0 if name else 1)')"; then
      ok "token works: the bot is called $NAME"
    else
      bad "Discord did not accept that token (or there is no internet). Try again."
      TOKEN=""
    fi
  done
  CHANNEL="${DISCORD_CHANNEL_ID:-$(ask 'Channel ID the bot should listen in')}"
  OWNER="${DISCORD_OWNER_ID:-$(ask 'Your own Discord user ID')}"
  WORKDIR="${CCDB_WORKING_DIR:-$(ask 'Folder where your projects live' "$HOME/projects")}"
  WORKDIR="${WORKDIR/#\~/$HOME}"
  DEFAULT_BACKEND=claude; [ "$HAVE_CLAUDE" = 0 ] && DEFAULT_BACKEND=codex
  BACKEND="${CCDB_BACKEND:-$(ask 'AI engine: claude or codex' "$DEFAULT_BACKEND")}"
  mkdir -p "$WORKDIR"

  TOKEN="$TOKEN" CHANNEL="$CHANNEL" OWNER="$OWNER" WORKDIR="$(cd "$WORKDIR" && pwd)" BACKEND="$BACKEND" ROOT="$ROOT" \
  uv run --no-sync python - <<'PY'
import os, re, secrets
from pathlib import Path
e = os.environ
home = str(Path.home())
values = {
    "DISCORD_BOT_TOKEN": e["TOKEN"],
    "DISCORD_CHANNEL_ID": e["CHANNEL"],
    "DISCORD_OWNER_ID": e["OWNER"],
    "CCDB_WORKING_DIR": e["WORKDIR"],
    "CCDB_BACKEND": e["BACKEND"],
    "CCDB_API_SECRET": secrets.token_urlsafe(32),
    "CCDB_DECK_HOME": f"{home}/.local/state/discord-ai-crew/deck-home",
    "CCDB_DECK_SERVER": f"{e['ROOT']}/deck/server.mjs",
}
text = Path(".env.example").read_text()
for key, val in values.items():
    text, n = re.subn(rf"^{key}=.*$", lambda _m: f"{key}={val}", text, count=1, flags=re.M)
    if not n:
        text += f"\n{key}={val}\n"
p = Path(".env")
p.write_text(text)
p.chmod(0o600)
PY
  ok ".env written (only you can read it)"
fi

# Read the settings back for the next steps.
set -a; . ./.env; set +a

# ── 4. Working style and skills ─────────────────────────────────────
bold "4/5  Turning on the working style (plan first, Deck cards, short replies, Jog)"
WD="${CCDB_WORKING_DIR:-$HOME/projects}"
mkdir -p "$WD"
if [ -e "$WD/AGENTS.md" ]; then
  ok "$WD/AGENTS.md already exists (left as it is; see templates/AGENTS.md for ours)"
else
  cp templates/AGENTS.md "$WD/AGENTS.md"; ok "wrote $WD/AGENTS.md"
fi
if [ ! -e "$WD/CLAUDE.md" ]; then
  printf '@AGENTS.md\n' > "$WD/CLAUDE.md"; ok "wrote $WD/CLAUDE.md (points Claude Code at AGENTS.md)"
fi
for dest in "$HOME/.claude/skills" "$HOME/.agents/skills"; do
  mkdir -p "$dest"
  for s in skills/*/; do
    name="$(basename "$s")"
    if [ -e "$dest/$name" ]; then continue; fi
    ln -s "$ROOT/skills/$name" "$dest/$name"
  done
done
ok "skills linked into ~/.claude/skills and ~/.agents/skills"

# ── 5. Start ────────────────────────────────────────────────────────
bold "5/5  Starting"
if [ "$NO_START" = 1 ]; then
  ok "setup done. Start any time with: ./scripts/start.sh"
  exit 0
fi
echo "  The Deck will be at ${CCDB_DECK_URL:-http://localhost:8793/}"
echo "  Stop the bot with Ctrl+C. Start it again later with ./scripts/start.sh"
exec ./scripts/start.sh
