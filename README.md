# discord-ai-crew

**Your own AI crew in Discord.** Every Discord thread becomes its own AI coding session
(Claude Code by default, OpenAI Codex as an option) working in a folder on your computer.
You talk (or send voice messages); it plans with you, asks its questions on a simple web page
called the **Deck**, builds what you approve, and keeps every reply short enough to read on a phone.

![A voice message in Discord turns into six Deck cards, which are answered one by one and sent back to the AI in one go](docs/media/deck-demo.gif)

<sub>18 seconds, made-up example (a bakery planning a booking page). [MP4 version](docs/media/deck-demo.mp4).</sub>

| The Deck: each decision is a card with lettered choices and a recommended pick | A reply in Discord, with the Jog card under it |
|---|---|
| ![The Deck page with cards for a bakery booking page; one card shows four choices, the recommended one outlined, and a short discussion beside it](docs/media/deck.png) | ![A Discord thread: a voice message from the owner, the bot's short reply, and the Jog card saying where things stand and what's next](docs/media/discord-reply-jog.png) |

- **One thread = one session.** Run several jobs at once without them stepping on each other.
- **Plan first, then build.** New chats start in plan mode. Decisions show up as cards on the Deck
  with lettered choices and a recommended pick. You answer them in one go.
- **Jog.** After every reply the bot shows a short card: what this is, where we are, what's next.
- **Ultrabuild.** Approved plans are built in parallel parts; a second AI checks each part before it counts.
- **Ultraplan (optional).** One chat where you talk about everything; it passes each part to the right project.
- **Skills included.** Plan mode, Ultrabuild, build interview, build researcher, project audit,
  long loop and Ultraplan, as plain Agent Skills folders.

> Not affiliated with Anthropic or OpenAI. "Claude" and "Claude Code" are trademarks of Anthropic,
> PBC; "OpenAI" and "Codex" are trademarks of OpenAI.

---

## Quick start (about 5 minutes, no programming needed)

You need a computer that stays on while you use the bot (Mac, Linux, or Windows with WSL),
and a Claude subscription or API key (or a ChatGPT/OpenAI account for Codex).

### 1. Make your Discord bot

1. Go to <https://discord.com/developers/applications> and click **New Application**. Give it any name.
2. Open **Bot** on the left. Click **Reset Token**, then **Copy**. Keep this token private: it is the
   bot's password. You'll paste it into the setup in step 3.
3. On the same page, turn on **Message Content Intent** and click **Save Changes**.
4. Open **OAuth2 → URL Generator**. Tick **bot**, then under permissions tick
   **Send Messages**, **Send Messages in Threads**, **Create Public Threads**, **Manage Threads**,
   **Read Message History**, **Attach Files**, **Add Reactions** and **Use Slash Commands**.
   Open the link at the bottom and add the bot to your server.
5. In Discord: **User Settings → Advanced → Developer Mode** on. Now you can right-click a channel and
   pick **Copy Channel ID**, and right-click your own name and pick **Copy User ID**. You'll need both.

### 2. Install the tools

- **Node.js 20 or newer**: <https://nodejs.org> (pick LTS).
- **Claude Code**: in a terminal run `npm install -g @anthropic-ai/claude-code`, then run `claude`
  once and log in. (Using Codex instead? `npm install -g @openai/codex`, then `codex` to log in.)
- **git**: usually already there. Check with `git --version`.

You don't need to install Python yourself: the setup installs `uv`, which brings its own Python.

### 3. Download and run the setup

```sh
git clone https://github.com/Pu11en/discord-ai-crew.git
cd discord-ai-crew
./setup.sh
```

The setup checks your computer, then asks for:

1. the bot token (hidden while you paste; it checks the token with Discord),
2. the channel ID,
3. your user ID,
4. the folder where your projects live (default `~/projects`),
5. which AI to use (`claude` or `codex`).

It writes everything to a private `.env` file, turns on the working style, and starts the bot.
Only you (the user ID you gave) can use it.

### 4. Say hello

Type a message in the channel you picked. The bot opens a thread for it and answers there.
Open the Deck at <http://localhost:8793/> to see and answer its questions.

To stop the bot press **Ctrl+C**. To start it again later: `./scripts/start.sh`.
Just want to check your computer first? `./setup.sh --check` changes nothing.

---

## Run with Docker

If you'd rather keep everything in a container:

```sh
git clone https://github.com/Pu11en/discord-ai-crew.git
cd discord-ai-crew
cp .env.example .env            # then fill in the three Required lines (token, channel ID, user ID)
mkdir -p projects               # your projects live here (or set PROJECTS_DIR=/path/to/folder)
docker compose run --rm crew claude   # first time only: log Claude Code in, then type /exit
docker compose up -d --build
```

The Deck is at <http://localhost:8793/>. Logs: `docker compose logs -f`. Stop: `docker compose down`.
For Codex, build with `INSTALL_CODEX=1 docker compose up -d --build` and set `CCDB_BACKEND=codex`.
An API key works too: put `ANTHROPIC_API_KEY=...` in `.env` instead of logging in.

---

## How you work with it

The working style is **on by default**. `setup.sh` copies [`templates/AGENTS.md`](templates/AGENTS.md)
into your projects folder (Claude Code reads it through a one-line `CLAUDE.md`; Codex reads
`AGENTS.md` directly). It tells the AI to:

- start each job with a short "here's what I heard, here's what I'll do",
- put every decision you'd care about on the Deck as a card instead of asking in chat,
- keep replies short, plain and phone-sized, with the proof when something is done,
- plan before building, and build only after you answer the build-order card,
- save a git commit before each change so "undo that" always works,
- ask before anything that sends, deletes, spends money or publishes.

It's a plain text file. Edit it, or delete a section to switch that habit off.

### The Deck

A local web page (in [`deck/`](deck/)) with one tab per project. The AI posts questions as cards with
lettered choices and its recommended pick; you answer in any order and press **Send** to hand all
your answers back at once. Start it on its own with `./scripts/start.sh --deck`.
To open it on your phone over Wi-Fi, see [`deck/README.md`](deck/README.md) (the `--lan` option).

### Skills

[`skills/`](skills/) holds the skills the working style uses. `setup.sh` links them into
`~/.claude/skills` and `~/.agents/skills`. See [`skills/README.md`](skills/README.md).

| Skill | Use |
|---|---|
| `plan-mode` | Turns what you say into Deck cards, then a plan with "works when" and build-order cards |
| `ultrabuild` | Builds an approved plan in parallel parts, each checked by a second AI |
| `build-interview` | Intake for anything new to build: asks only what's missing, in one batch |
| `build-researcher` | Finds the proven way to build something before building it |
| `project-audit` | Evidence-backed review of a project with the top fixes ranked |
| `long-loop` | The shape for jobs that run for hours or overnight |
| `ultraplan` | Splits one long message about several projects and sends each part to its project |

### Handy commands in Discord

Type `/` in the channel to see them all. A few to start with: `/help`, `/stop` (stop the current
reply), `/backend` (switch between Claude and Codex for a thread), `/model`, `/rewind`.

---

## For developers

### What's inside

| Folder | What it is |
|---|---|
| `claude_discord/` | The Discord bot: threads, sessions, slash commands, Jog, Deck cards, Ultraplan, Ultrabuild, local API |
| `claude_code_core/` | Runs the agent CLIs (Claude Code, Codex, local, AG-UI) and parses their streams |
| `claude_teams/` | Optional Microsoft Teams front end |
| `deck/` | The Deck: one Node script and one HTML page, no dependencies |
| `skills/` | Agent skills (plain `SKILL.md` folders) |
| `templates/AGENTS.md` | The default working style |
| `extensions/` | Optional extras (feature workflow, harness audit) |
| `tests/` | About 7,000 tests (`make test`) |

### Settings

`.env.example` lists the common settings with notes. Every setting, including the optional ones,
is in [`docs/all-settings.env.example`](docs/all-settings.env.example). The most useful:

| Setting | Meaning |
|---|---|
| `CCDB_BACKEND` | `claude` (default) or `codex` |
| `CCDB_WORKING_DIR` | where new chats start; each project is a folder inside it |
| `CCDB_PERMISSION_MODE` | how much the agent may do without asking (`acceptEdits` by default) |
| `CCDB_ALLOWED_USER_IDS` | extra people allowed to use the bot (comma-separated user IDs) |
| `CCDB_DEFAULT_MODE` | `plan` makes new chats start in plan mode |
| `CCDB_ULTRAPLAN_THREAD_ID` | the thread to use as your Ultraplan chat |
| `CCDB_ALERTS_CHANNEL_ID` | where "build finished / build broken" pings go |
| `API_HOST` / `API_PORT` / `CCDB_API_SECRET` | the local API sessions use for helpers, Deck cards and Jog |

### Develop and test

```sh
uv sync                  # all packages plus dev tools
make test                # full test suite in parallel
make verify              # format check, lint, types, tests
cd deck && node --test test/*.test.mjs   # Deck tests
```

Run the bot without the setup script: `cp .env.example .env`, fill it in, then `uv run ccdb start`.
Run it as a background service on Linux with systemd: point a user unit at `scripts/start.sh`
(the Deck has its own helper: `deck/deploy/deck-service.sh`).

### Security notes

- Only `DISCORD_OWNER_ID` and `CCDB_ALLOWED_USER_IDS` can start sessions.
- The local API listens on `127.0.0.1` and needs `CCDB_API_SECRET`.
- `.env` is written with owner-only permissions and is git-ignored. Never commit it.
- The agent works with your user's file permissions. Pick `CCDB_PERMISSION_MODE` with care.

---

## Credits

discord-ai-crew is built on two MIT-licensed projects:

- **ebi-agent-chat-relay** (formerly claude-code-discord-bridge) by Masahiko Ebisuda: the Discord ↔
  agent relay at the heart of the bot. <https://github.com/ebibibi/ebi-agent-chat-relay>
- **grill-with-ui** by Jason Ku: the question page the Deck grew from.
  <https://github.com/jasonku09/grill-with-ui>

## License

MIT. See [`LICENSE`](LICENSE) (and [`deck/LICENSE`](deck/LICENSE) for the Deck).
