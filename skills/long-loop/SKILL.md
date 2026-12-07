---
name: long-loop
description: "Use when setting up work that should run for hours, overnight or across many sessions until a goal is met: 'keep working until it's done', 'run this overnight', 'loop until', 'keep improving it', a /goal run, a nightly or recurring improvement job, or writing the prompt for any autonomous agent loop. Gives the proven loop shape: an outside pass/fail check, memory in files, one small step per round, git and a progress log. Not for a single normal task."
metadata:
  version: 1.0.0
  domains: [loops, long-running, autonomy]
  type: template
  sources: "Anthropic long-running agent harnesses; Claude Code /goal docs; OpenAI ExecPlans and long-horizon Codex; Karpathy autoresearch; Huntley 'Ralph' loop; Cursor scaling agents; Willison on agentic loops"
---

# Long loop

Every proven long-running loop has the same core: a check outside the model that says pass/fail, memory in
files on disk, one small step per round, and git plus a progress log for every step. Exhortations ("keep
going!") matter far less; enforce stopping from outside (`/goal`, a turn cap, the scheduler).

## Before starting, answer five things (decide them yourself; don't ask the user)
1. Done = one measurable end state + the exact command that proves it.
2. Can it check its own work? If no near-perfect check exists, build that first.
3. What may it touch (allowed paths) and never touch (tests, eval harness, secrets, live client systems)?
4. What stops it: done, a cap on rounds or time, or the same item stuck 3 times.
5. Who signs off: the user sees a finish message; nothing publishes without their yes.

## Files it keeps
`specs/` or the plan (goals, non-goals, written for a reader with zero context) · `plan.json` (items with
`"passes": false`) · `progress.md` (one entry per round: item, change, evidence, next) · `decisions.md`
(surprises and choices, one line each).

## The round prompt (fill the placeholders)
```
You are one round of a long-running loop. You have no memory except these files.
GOAL: <GOAL>
DONE WHEN: `<CHECK COMMAND>` exits 0 AND <ACCEPTANCE>.
Read progress.md, plan.json, decisions.md and `git log -20`. Run `<SMOKE COMMAND>`;
if it fails, fixing it is this round's job.
Pick the highest-priority item with "passes": false. Search the code before assuming it's
missing. Implement it fully: no placeholders or fake stubs.
Run `<CHECK COMMAND>` (use `<FAST CHECK>` while iterating). After 3 failed tries on this
item, mark it "blocked" with the reason in decisions.md, revert, and end the round.
Keep only if checks pass and <METRIC> is no worse; otherwise revert. Equal? Keep the simpler.
Set "passes": true only for this item, with evidence (command + output tail).
Append to progress.md; note surprises in decisions.md; commit "<item>: <summary>".
Never edit tests, the eval harness or <PROTECTED>. Stay in <ALLOWED PATHS>.
No secrets, deploys, pushes to main, deletes or spending. Keep output short; logs to logs/.
Don't ask the human; record blockers and continue. When all pass and DONE WHEN holds,
write "ALL DONE" with the evidence in progress.md.
```
Outer stop: <MAX ROUNDS> or <TIME>, whichever comes first. Fresh context each round is fine; everything
important lives in the files.

## Pick the runner
- An approved plan with several parts → the ultrabuild skill (parallel parts in worktrees, independent
  checks, one finish message).
- One measurable condition in this session → `/goal "<end state>, check: <command>, or stop after 20 turns"`.
- Recurring improvement (nightly or weekly) → a scheduled task in the bot running this round prompt;
  judge it by a fixed scoreboard (the check command's numbers over time).
- Scheduled runs decide on their own and never ask: no choices or Deck cards; post the result in a few
  plain lines.
- Parallel agents only for independent items; start with one.
