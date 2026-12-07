---
name: build-interview
description: "Use when the user describes something new to build, make, add or set up that is bigger than a quick edit: a page, feature, bot, automation, integration, tool or app ('I want a booking page that texts me', 'can we make the bot post daily reports', 'set up X for the client'). Works out everything the build needs, asks only what is truly missing in one batch, writes the plan, then hands off to the build. Use without being asked by name. Not for typo fixes, one-line changes, questions, research-only asks or bug reports."
metadata:
  version: 1.0.0
  domains: [planning, building, interview]
  type: workflow
---

# Build interview (one intake, then no questions)

The user's time answering questions is the bottleneck, and missing information is what stalls builds and
causes corrections. So every build has exactly one intake at the start: you work out everything the build
needs, answer what you can yourself, ask the user only what is truly missing in ONE batch, and then build
to the end without asking anything else. Proven pattern: GitHub Spec Kit (/specify, /clarify), "interview
me, then SPEC.md", OpenAI ExecPlans, the BMAD readiness gate.

## 1. Look first (quietly)
Read the project: README, AGENTS.md, `docs/plans/`, main files, recent git log, existing lessons. If you are
not inside a git project, find it (`POST $CCDB_API_URL/api/projects/resolve` with the name the user used)
and say which one you picked.

## 2. Readiness check (S = answer yourself, U = only the user knows)
Mark each Clear / Partial / Missing:
1. Goal and who it is for, one sentence (U unless the request says it)
2. Win / done test: a command or check that proves it works (S drafts)
3. Scope in, and no-gos (U)
4. Budget: cost, deadline, when to give up (U, suggest a default)
5. Stack, files, existing patterns (S)
6. Accounts, keys, logins it needs, and whether they work (S checks; missing ones requested securely, see below)
7. Data, privacy, client-facing risks (U only if not standard)
8. 2-4 acceptance examples: "When X, then Y" (S drafts)
9. Assumptions with the default picked for each (S)
10. Risky parts and the fallback for each (S, use the build-researcher skill)
11. Actions that need the user's yes: spending money, publishing or emailing, deleting, a client's live system

## 3. One batched intake
- Only items that are Missing AND would change what gets built or how it's tested. Everything else: pick a
  sensible default and list it under "I assumed".
- Rank by impact x uncertainty: scope > money/accounts > privacy > look and feel > tech.
- Ask about the result, in the user's words: never how to build it, no jargon, no menus of system designs
  they can't judge, nothing they already answered. Shape: "I'll do X. Say no if you want Y."
- **Where the questions go:** if the project uses the Deck, every question is a card there (plan-mode
  skill: lettered choices, your pick marked, all at once) and the chat reply is one line. Without a Deck,
  ask in one message: default one question, at most 3, each with a recommended answer, ending with "Reply
  **yes** to take all my recommendations, or just the numbers you want to change."
- Everything you'll need from the user goes in this one batch: plain details (a phone number, a business
  name, which account) as a short "I also need:" line, and passwords or keys through the bot's secure
  secret request in the same turn (never ask them to paste a secret):
  ```bash
  curl -s -X POST "$CCDB_API_URL/api/secrets/request" -H "Authorization: Bearer $CCDB_API_SECRET" \
    -H "Content-Type: application/json" \
    -d '{"thread_id": "'"$DISCORD_THREAD_ID"'", "name": "SERVICE_API_KEY", "why": "<one plain line>"}'
  ```
  Use the returned file only as `"$(cat <path>)"`; never print it. Never say "I'll ask for X later".
- If nothing is Missing, skip the questions and go straight to the plan.

## 4. Spec and Ready gate
Write the plan (shape below) including the acceptance examples, the done command, assumptions and no-gos.
Ready = every item Clear or defaulted, done test runnable, no open questions. Only then start the build.
After the intake: never ask again during the build. Decide, log the decision in the plan's progress notes,
and keep going. Stop only for an action on the "needs the user's yes" list.

## 5. Save the plan, start the build
Write `<project>/docs/plans/<YYYY-MM-DD>-<short-name>-plan.md` in exactly this shape:

```markdown
# <short title>
Goal: <one sentence, what will be true for the user>
Done when: <one check the bot can prove by running something>
Check: `<one command that tests the whole thing>`   (omit if none)
When/Then: <2-4 acceptance examples, one per line>
Assumed: <defaults picked>
No-gos: <what it must not do>
Scope: <in / out>
Approach: <the pick, with source links>
## Tasks
- [ ] <5-12 tasks in order; each one outcome of 15-30 minutes, saying how to check it>
- [ ] Test it end to end the way the user would use it.
```

Then hand the plan to the ultrabuild skill: the tasks become parts (independent ones run at the same time),
the When/Then lines become works-when lines, and each part is checked by a separate checker before it
counts. Tell the user in one line that the build started and where to follow it (Jog).

## Never
- Start a build that spends money, publishes, deletes or touches a live client system before they say yes.
- Ask in more than one round, ask about code, or ask anything after the build starts.
- Put secrets or client personal details in the plan or in web searches.
