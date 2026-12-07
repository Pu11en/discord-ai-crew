# Skills

Agent skills that go with discord-ai-crew: how a session plans with the user through the Deck, builds
approved plans, and runs long jobs. Each folder is a plain Agent Skills folder (`SKILL.md` plus optional
`references/` and `scripts/`), so it works with Claude Code and Codex alike.

| Skill | What it does |
|---|---|
| `plan-mode` | Turns what the user says (often by voice) into question cards on the Deck, with lettered choices and a recommended pick, then runs an end flow (summary, plan map, works-when and build-order cards). |
| `ultrabuild` | Builds an approved plan as parallel parts in separate git worktrees; a different AI checks each part against its works-when lines before it counts, then parts are merged. |
| `build-interview` | One intake for a new build: works out what's needed, asks only what's missing in one batch, writes the plan, hands off to ultrabuild. |
| `build-researcher` | Finds the best-proven way to build something (working repos, papers, official docs) before anyone builds it. |
| `project-audit` | Read-only, evidence-backed audit of a project with the top findings ranked and one change to do first. |
| `long-loop` | The proven shape for work that runs for hours or overnight: an outside pass/fail check, memory in files, one small step per round. |
| `ultraplan` | Router chat: splits a long message about several projects into word-for-word pieces and sends each to that project's main chat. |

## Install

Copy or symlink the folders into the skills folder your agent reads:

```sh
# Claude Code
mkdir -p ~/.claude/skills
for s in skills/*/; do ln -s "$PWD/$s" ~/.claude/skills/; done

# Codex and other agents that read ~/.agents/skills
mkdir -p ~/.agents/skills
for s in skills/*/; do ln -s "$PWD/$s" ~/.agents/skills/; done
```

Use `cp -r` instead of `ln -s` if you prefer a frozen copy. Symlinks keep `git pull` as the update path.

## Settings

- The bot's HTTP API: `CCDB_API_URL`, `CCDB_API_SECRET`, and `DISCORD_THREAD_ID` (set by the bot in each session).
- The Deck (used by `plan-mode/scripts/deck.py`): `DECK_HOME`, `DECK_SERVER`, `DECK_NODE`, `DECK_URL`
  (the bot's `CCDB_DECK_*` names work too). See `plan-mode/references/deck.md`.
- Optional: `USUAL_ANSWERS` (the user's standing answers list, default `~/.agents/usual-answers.md`),
  `BOT_PROJECT_DIR` and `PROJECTS_DIR` (used by `ultraplan`).
