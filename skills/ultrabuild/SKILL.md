---
name: ultrabuild
description: "Use when a build starts or runs: the user answered a project's build-order card ('A', 'go', 'build it'), a plan is approved and ready to build, you are an Ultrabuild part, checker or merge session (your brief starts with [ULTRABUILD ...]), or the bot woke you about a build (part stopped, budget reached, build finished). Builds an approved plan as parallel parts in separate git worktrees, each passed by an independent checker before it counts. Not for planning (plan-mode) or small fixes."
metadata:
  version: 1.0.0
  domains: [build, parallel, worktrees, review, alerts]
  type: workflow
---

# Ultrabuild

The one place that runs every build. A build = one approved plan in one project. Its parts run at the
same time, each a fresh session in its own git worktree with a short exact brief; a separate checker
(a different AI from the builder) checks each part against its works-when cards before it counts;
passed parts merge into the build branch. The bot runs it (`/api/builds`). Treat the user as asleep:
the build runs without them.

## 1. Start (the planning session, when the user answers the build-order card)
1. **Code research first, per part** (build-researcher skill). If you keep a shared research library
   (e.g. `~/.agents/research/INDEX.md`), check it before any new search and add what you find. Proof per
   pick: a working repo with real results or a paper with numbers; vendor posts are background only.
   Big decisions (architecture, anything saving data, sending or money) also get a small side-by-side test
   of the top 2 and the second AI researching the same question on its own, then compare.
   Time: up to ~30 minutes per new kind of part, more only for big decisions.
2. Split the plan into parts that each build and can be checked on their own (slices), each finishable in
   under an hour. Parts that touch different things run at the same time; a part that needs another waits
   for it (`after`). Prefer more, smaller parts.
3. Per part: `name` (lowercase-dashes), `goal` (one plain line), `cards` (the user's answers that shape it,
   in their words), `works_when`, `after`. Two lines always go in `cards` (the brief shows them):
   - **Reuse first:** the libraries or existing code to reuse as-is, each checked to be real, maintained and
     licensed (AI-suggested libraries sometimes don't exist), plus a known-good version to test against
     when there is one; or why none fits.
   - **Owns:** the files this part may change, so two parts never write the same shared file.
   Works-when lines are pass/fail with a threshold someone can run or watch ("posts within 1 s on a healthy
   run"), never absolutes the world can break ("never", "always", "exactly once") unless the design proves it.
4. **Contract check before starting:** send every part's goal and works-when to the second AI, read-only,
   for APPROVED / REVISE / BLOCKED: each line testable and possible, part small enough. Max 2 rounds.
   BLOCKED is never approved: ask the user in the chat as urgent. Parts that save data, send things or
   touch money also get a full design review.
5. Start it (key = the build-order card, so a repeated answer never starts it twice). Planning thread =
   the newest thread of the chat that answered, so updates never reopen a closed one:
```bash
curl -s -X POST "$CCDB_API_URL/api/builds" -H "Authorization: Bearer $CCDB_API_SECRET" \
  -H "Content-Type: application/json" --data @- <<'JSON'
{"title": "<plan name, the user's words>", "project_dir": "<absolute project path>",
 "planning_thread_id": "<this chat's thread id>", "user_id": "<the user's Discord id>", "key": "<project>-q142",
 "go_live": "ask", "budget_runs": null, "rules": "<one or two project rules parts must know>",
 "parts": [{"name": "form", "goal": "...", "cards": ["...", "Reuse first: ...", "Owns: ..."],
            "works_when": ["..."], "after": []}]}
JSON
```
   `go_live`: `"plan"` only for the user's own project when the approved plan says it goes live; anything
   touching a client's live system is `"ask"` (their yes every time). `budget_runs`: from their budget card
   (`null` = no limit). Don't ask the user which AI to use; the bot's configured builder and checker apply.
   Save the spec as JSON in the project (`design/.../<name>-build.json`) so a fresh session can restart it.
6. Tell the user clearly, one line: "Build started: <plan>, N parts at once, each checked before it counts."
   When a build finishes and the next one is already planned and approved, start it and say so.
7. If the bot answers 503 (Ultrabuild off), run the same method yourself: independent parts as parallel
   sub-agents in separate git worktrees, then a fresh reviewer sub-agent per part against its works-when
   lines before it counts, then merge. Same rules, same proof.

Status any time: `GET $CCDB_API_URL/api/builds/<id>` (every part's state, `jog` line).
**Thinking level per role:** builders highest, checkers high, merge normal. After a couple of builds compare
first-check pass rate and failed checks; step down if there is no gain.

## 2. Part (your brief says [ULTRABUILD PART])
- Report only with the exact command in your brief: it carries your session's own token (a builder can
  never pass its own check). A session silent for hours gets one reminder, then its part stops.
- Stay in your worktree and branch. Read the project's AGENTS.md. Tests first, smallest change, commit.
- Do exactly your goal and its cards; do not widen scope. Change only the files your **Owns** line names
  unless the goal needs more; never reformat or move shared files. Reuse what **Reuse first** names.
- Keep `ULTRABUILD-PROGRESS.md` in your worktree: done / what failed and why / next, short, committed with
  each change. Read it first on any resume or fresh start.
- Done = every works-when line works and the project's checks pass. Then report `built` with proof
  (commit sha + the check command and its output) and end your turn. The bot closes you after the check.
- A failed check comes back as a message: fix exactly the findings, commit, report `built` again.
- **Impossible:** if a works-when line cannot be met as written, stop and report it (`impossible` where the
  bot supports it, else `surprise`) with the plain reason. Never fake a pass, never edit the checker's tests.
- **Surprise** (needs the user's decision, outside the plan, money, publishing, a client's live system, a
  missing key): stop and report `surprise` with a plain summary and lettered choices, your pick marked. Only
  your part stops. Never ask in Discord yourself, never wait, never push, deploy or restart.

## 3. Check (your brief says [ULTRABUILD CHECK])
- You did not build this. Judge the result, not the builder's reasoning or notes. Check the commit named
  in your brief; later commits are not merged.
- For every works-when line: **run it** or watch it yourself and note the evidence (reading code alone is
  not enough). Read the diff against the base. Run the project's tests. Try to break each line (empty input,
  wrong order, restart between messages) **in normal use of the project's real setup**.
- **Scope:** read the build's rules (`GET $CCDB_API_URL/api/builds/<build id>`, field `rules`) and obey any
  CHECKER SCOPE there. Only a break of a works-when line you can show in normal use fails. A kill or crash in
  the middle of one step, a forced network failure, a stalled server, a flood of messages mid-crash, or a
  race needing exact timing is a **note**, not a fail: list it under "notes" with a pass verdict. Never
  invent a new rare scenario to fail a part.
- List every finding, then mark which ones fail a works-when line. Fail when: a line has no evidence, a
  test is missing for new behaviour, checks fail, the change does more than its goal, a library is
  hand-written that **Reuse first** named, or it breaks something outside the part.
- Read the checklist lines added from earlier misses (in your brief) and check each one.
- **Replay set:** if the project keeps a replay or regression set of past user corrections, run it before
  passing any part. Any replay failing fails the part (it brings back a mistake already corrected).
- Change nothing, commit nothing. Report once (`pass` needs proof: commands and output), end your turn.

## 4. Merge (your brief says [ULTRABUILD MERGE])
- In the merge worktree: `git merge --no-ff <part branch>`, solve every conflict so both sides keep
  working (read both goals), run the project's checks, commit, report `merged` with the sha and output.
- A conflict that needs the user's choice: report `surprise` with choices instead. Never drop a side to make it fit.

## 5. When the bot wakes the planning session
Outside plan mode nothing goes on the Deck: anything that needs the user is asked **right in the chat as
urgent**, plain words, lettered choices, your pick marked. Tell the user only when a part passes, a part
needs them, or the whole build finishes; stops and restarts with fixes go in the plan file and Jog only.
The same problem is one alert, not one per stop.
- **Part stopped on a real choice for the user**: ask in the chat as urgent; on their answer
  `POST $CCDB_API_URL/api/builds/<id>/resume` with `{"part": "<name>", "note": "<their answers>"}`.
  Other parts never wait.
- **Part failed its check once**: resume with an exact fix note.
- **Part failed its check twice** (tries are counted for the whole build and never reset by a resume):
  stop patching. (1) Code research: a proven library or repo that already does this job, reused as-is;
  (2) a fresh design review by the second AI that also asks whether a works-when line promises the
  impossible; (3) shrink or split the part at a clean boundary. Resume it as a **fresh session** with the
  design file. If the redesigned part fails twice more: ask the user in the chat as urgent; no third design.
- **Long resume notes** (over ~2000 characters): put them in a file in the project and point the note at it.
- **One part holds the build up for 2+ hours**: merge the parts that already passed into the main branch now
  (local, full checks first); they go live at the next batched restart. Tell the user in one line. No push,
  no extra restart.
- **Budget reached**: ask the user in the chat as urgent (raise / no limit / stop here, your pick marked);
  on their answer `POST .../resume` with `{"budget_runs": <n or null>}`.
- **Finished**: run the project's full checks on the build branch, merge it into the main branch with a
  commit, go live only as `go_live` allows (restarts batched), then one message: what was built, proof per
  part, what's left, how to undo (the build branch and the merge commit). Save a progress note in the
  project. Finished or broken, even at night: one alerts-channel ping + a Jog line.

## 6. After every build (learning)
- **Checker learns:** compare what the checker passed with what broke later (final whole-build try,
  post-merge checks, real use). One checklist line per real miss, added to future checker briefs.
- **Drop unhelpful steps one at a time:** optional steps (contract check, final try, lessons, thinking
  level) are switched off one per build and compared on first-check pass rate, failed checks, hours and
  sessions; keep only what helps. Record the result in the project's progress note.

## Done check
- [ ] Code research done per part; every brief has Reuse first + Owns; contract check passed.
- [ ] Every part has pass/fail works-when lines; nothing counted without a separate checker's pass with proof.
- [ ] "Build started" said once; messages only on pass / needs the user / finished; one alert per problem.
- [ ] If the project has a replay set, it passes on every part and on the merged branch; a part that fixes
      something the user corrected adds their exact words as a replay case.
- [ ] No Deck cards outside plan mode; no push, deploy, paid tool or client live change without the user's yes.
