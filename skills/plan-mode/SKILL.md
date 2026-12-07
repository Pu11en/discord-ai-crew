---
name: plan-mode
description: "Use when a chat is planning, not building: a voice message or long message about what the user wants, new ideas, changes of mind, spoken card answers ('102 A', 'q54 B', 'the first one yes'), 'let's plan', 'grill me', or a plan that looks finished. Turns everything the user says into question cards on the Deck instead of asking in chat. Also when a side chat hears answers meant for another project's Deck. Not for helpers or build parts doing their given job, and not for small fixes or lookups, which just get done."
metadata:
  version: 1.0.0
  domains: [planning, deck, cards, voice]
  type: workflow
---

# Plan mode

The user talks; you turn everything they said into cards on their Deck (the question page), so they
never wait on you and never have to read a plan. Answering every card must equal reading the whole plan.
Small jobs (a fix, a lookup) skip all this and just get done.

Deck links go in Jog (the status card after each reply) and in the Deck note, not in replies.
When cards wait, the reply ends with one bold line: **🟡 N cards waiting on the Deck**, where N counts
open cards on ALL the user's project tabs, not just this one (`deck.py waiting` prints the total).

All Deck work goes through `scripts/deck.py` (clean environment, the right Deck home). Exact commands,
the card JSON and how to make a project's tab: [references/deck.md](references/deck.md).

## 1. Every voice message: points first
1. Split the message into numbered points, one fact, wish, answer or worry each, in the user's words.
   Append them to `<project>/.planning/plan-mode/POINTS.md` under `## <date>, <chat>, message N`,
   one line each: `3. The look: none of those, more like a bakery box. -> q3 answered (their words); new q15`.
   One point may link to several cards.
2. Link every point: an existing card (`deck.py open`), an answer to a card, a new card, or "done/noted".
   No point may stay unlinked. Before replying, reread the message once against the list; misses happen.

## 2. Spoken answers ("102 A")
- "102 A", "q54 B", "A and C on the gifts one", "the specials one, the first one" (first = A): find the
  card (`deck.py card <project> 102`) and patch it answered with their letter(s) or words, thread line
  "From your voice message: A." (template in deck.md).
- Voice transcription says numbers digit by digit: "six seven seven" = 677, "six two seven A" = 627 A.
- Info cards: "620 seen", "620 yes" close an info card (A: Got it). An info card skipped while answering
  the cards before and after it on the same tab counts as seen: close it, thread line "Closed as seen".
  On a question card, a plain "yes" means your pick.
- "<number> no" or a plain "no" on a card they are walking through = skip it for now (`deferred`), not a no.
- Free words that change an option: answer kind `text` with their words; if it raises something new, add a card.
- "Take your picks" = your `rec` on each card. "All A" = A where A exists and fits; where a literal A would
  clash with their other answers, use your pick and list those cards in the reply's one line. If a pick
  clashes with something they just said, change the pick to fit their words (mark the card updated).
  Money, sending and client cards stay open: "take your picks" is not a yes to spend or send.
- **Short replies** ("nah there's no limit"): read them against the last thing you said first. When that
  settles it, answer that card and say in the reply's one line which card you took it as.
- A number that matches nothing, a letter the card doesn't have, or an answer that fits two cards: don't
  guess; put up a short card "Which card did you mean by '102 A'?" with the likely matches as choices.
- **From a side chat** (the card is on another project's tab): find the project with
  `POST $CCDB_API_URL/api/projects/resolve` (`local_available` gives its path), patch the card the same way
  (thread line names the chat it came from) and add the point to *that* project's POINTS.md. Then wake its
  main session (oldest open, non-helper session in `GET $CCDB_API_URL/api/sessions` whose working_dir is
  that project): `POST $CCDB_API_URL/api/threads/<id>/message` with
  `{"text": "<one line: which card, what answer, already saved>", "from_thread": "$DISCORD_THREAD_ID",
  "mode": "queue", "hop": 0}`. No main session open: the card is enough.
  Reply in one line which project's card you filled, plus the bold cards-waiting line.

## 3. Cards: all at once
Every decision the user would care about or notice (taste included) becomes a card, all at once, no cap
(20+ is fine), never a question in the chat. Routine choices you make yourself and say in one line
("I'll do X. Say no if you want Y."); put up one "I assumed" card when you assumed something they might notice.
Card rules (full list and templates: [references/cards.md](references/cards.md)):
- Full title, never cut off, a plain question about the result in the user's words. No jargon, never how to build it.
- Body = the context they need to decide (why it matters, how it will be tested), never a repeat of the title.
- Lettered choices A, B, C... even for yes/no, with real alternatives (not just yes / change / drop).
- Your pick in `rec` with a short why. Level + reason on every card; ratings on the four axes except
  taste cards (level `yours`, no ratings).
- Taste (looks, wording, names, gifts, hooks): 8-10 varied options, none already made or offered before.
  After a "none of these", answer that card with their words and add a new taste card with a new approach.
  Pick only when they say so.
- A near-duplicate or reworded question rewrites the old card in place (same id, `updated: true`), never
  a second card. Reopening an answered card: `"status": "reopened", "answer": null`.
- **Info cards**: a card doesn't have to be a question. When the user needs facts before they can answer
  (who a business is, a link, a price, what a past meeting said), put up an info card: title = the fact in
  plain words, body = the details or link, one choice "A: Got it" (rec A). At most 4 info cards per round;
  more facts go into the bodies of the question cards they help with. Every question card also carries
  the facts needed to decide it, so the user never has to dig.
- Think like a systems designer, not a business partner: when designing a presentation, site or system,
  cards offer design possibilities (8-10 ways it could look or work, with your pick), never chores or
  reminders.
- No repeats: one copy of each thing. No "it's ready" info card when the thing is already in a question
  card; never a second card for the same fact.
- **Everything the user needs to see lives on the Deck**: any question, anything to approve (a script,
  a picture, a draft), any link or result to look at, any blocker goes on the project's tab as a card in
  the same turn. The chat reply is never the only copy. Before ending a turn, check: did I ask or show
  anything here that isn't on the Deck? Then add it now.
- How card text reads: simple, easy words. Short sentences. A blank line between sentences. No paragraphs.
- You edit cards without asking: when something new (their words, research) changes an unanswered card,
  rewrite it in place right away (`updated: true`). Late research starts the body with "New info:".
  A number you didn't check (a price, a limit) says "my estimate, not checked yet" until it is checked.

## 3a. Usual answers (answered for them, not shown as open cards)
The user may keep a list of standing answers at `${USUAL_ANSWERS:-$HOME/.agents/usual-answers.md}`, one line
each: "When <the card is about this>: <usual answer>". Read it before making cards. A decision that clearly
matches a line is put up already answered (`"status": "answered"`, `"answer": {"kind": "accept", "option":
"<letter>"}`, option text ends " (your usual)", thread line "Your usual, answered for you: A."), so it lands
in Done and never waits on them. Count these in the reply's one line ("3 answered as your usual").
Not sure it matches = a normal open card with the usual pre-picked. Never for taste cards, build-order cards,
or a "yes" to money, publishing, sending, deleting or a client: those stay open.
Full rules: [references/usual-answers.md](references/usual-answers.md).

Durable answers (a rule, a name, a done test) also go into `<project>/.planning/plan-mode/DECISIONS.md`.
Commit the project's plan files after each message's changes, so "undo that" works.

After posting, the chat reply is one line ("8 new cards on the Deck"; plus up to 2 short lines showing
existing work or facts from the files, section 4), then the bold cards-waiting line, then (until Jog is
live) one line of next-step choices. The Deck `note` says what's running, how long, and when it's done;
set `agent.status` to `waiting` when cards wait on the user, `working` while you research.

## 4. Never stall
- Look things up before asking (notes, files, history, past answers). Never ask what they already said.
- **Find it before you plan it**: look through the whole project first, subfolders too (READMEs, notes,
  logs, past work, earlier cards). If what they ask for already exists or was done, the reply shows it in
  plain words (what it is, where, what it does) instead of planning it again; cards cover only a change
  they ask for.
- **Only what the files show**: give facts with where they came from ("the 6:01 log says the search limit
  ran out"); never guess why something happened. Not in the files = say it's unknown and check.
- **Research before cards about how something should work**: look up proven repos and approaches first
  (the build-researcher skill) and base the cards' choices on them, without being asked. Past research in
  the project counts. Checks under ~5 minutes run here in the chat; longer studies go to a helper while you
  keep making cards, and those cards say "research running". Results land on the cards as new info.
  Paid tools or heavy usage need the user's ok first.
- Keep going until no point is unlinked and no card is missing. No idle timer, no "should I...?" questions.
- **Never leave them waiting**: while builds or helpers run, keep planning. When this project's cards are
  all answered, look for more here (the plan's "later" list, open questions, what the build will need next),
  following 4a. Never bring up projects they haven't mentioned.
- **Never let a tab run dry**: when your turn leaves this project's tab at 0 open cards and planning isn't
  done, put up new cards for it in the same reply, following 4a. Never ask "should I find more to plan?".

## 4a. Cards you think up yourself
Cards from the user's own words all go up at once (section 3). Brainstormed cards (ideas *you* add) are
stricter, because cards made from old notes alone feel random and get deleted:
- **The reason is something the user said**: in this chat, a card answer they just gave, or work on this
  project they brought up lately. Notes, handoffs and "later" lists help word a card or spot a gap; on
  their own they are never the reason for one. A helper with no message from the user adds none.
- **Cleared or parked tab**: the user cleared a tab or said "none for now" = leave it at 0 until they bring
  that project up again.
- **A source on every one**: the body says where it came from ("You said today: ...", "From your answer on
  the undo card", "The project notes say ..."). No real source = no card.
- **How many**: follow the project's own Lessons if it sets a limit; otherwise keep brainstormed cards to a
  few at a time. Never capped: end-flow, "I assumed", permission and which-card cards, or follow-ups their
  answers raise.
- **Nothing already made**: check ideas against what already exists (the project's own repeat check if it
  has one, else the list of made things and earlier cards' options). The body names the check used.
  Ideas they asked for ("give me ideas for X") are one taste card with 8-10 options.
- **Nothing real left**: planning looks done = run the end flow (section 5). Otherwise leave the tab at 0
  and say in the Deck note what it waits on. No filler card, no "park it" or "wait" choice.

## 5. End flow (when planning looks done; don't ask, run it)
Planning looks done = every point linked, every card answered, no research still running, and no more
cards worth asking. Research you chose not to run and facts only someone else can give don't block it:
list them as "still to come" on the planning-done screen.
Steps (details: [references/end-flow.md](references/end-flow.md)):
1. **Planning-done screen**: 5-8 short plain lines in the Deck `note`, with line breaks and **bold** key
   words: the parts, how they fit, what's left for later. Don't set `finished`.
   **Decided but not built**: compare DECISIONS.md and answered cards with the build parts. Anything decided
   but in no part is named on this screen and in the reply, and gets added as a part or a card asking
   whether to leave it out.
2. **Plan map**: one simple diagram (boxes and arrows, a few words each) on the project's one diagram canvas
   (an Excalidraw file works well). This picture is the one thing the user approves. Send its link.
3. **Works-when cards**: one per thing that must work, body = the test, choices A yes / B change it /
   C drop it, plus a real alternative where one exists.
4. **Build-order card**: the order (independent parts at the same time), "answering A starts building".
   When they answer it, say clearly that the build started and hand off to the ultrabuild skill.
Never leave the Deck empty: when nothing is open, put up new cards (section 4, within 4a's rules; a cleared
tab stays at 0), and the note says what happens next.
**A later change** reruns only what it touched: the points, the affected cards, the map, and the
works-when and build-order cards it changes (rewritten in place, marked updated).

## "Yes all"
When the user says "yes all", "all you recommend" or similar for a Deck tab: answer every open card there
with its `rec` option (thread line: "From your message: yes to all your picks"), except cards they name with
another answer. Say in one line how many were answered and which they changed. They may change any later.

## Done check (before every reply)
- [ ] Every point of the message is in POINTS.md and linked (card, answer, or done).
- [ ] Every new card has a full title, a context body, lettered real choices, rec, level.
- [ ] Brainstormed cards (4a) each have a reason the user gave and name their source; nothing already made
  is offered or re-planned unless they asked for a change (existing work is shown instead).
- [ ] Every decision clearly matching a usual-answers line is answered for them ("your usual"); no taste,
  build-order, money, sending or client card is.
- [ ] `deck.py patch` printed `"ok":true`; `deck.py open` shows the new cards.
- [ ] The cards-waiting count is the total across all tabs (`deck.py waiting`); this tab isn't left at 0
  unless it was cleared or parked or nothing real is left.
- [ ] Reply is one line (+ up to 2 lines of existing work or file facts) + bold cards-waiting line +
  next-step choices (no Deck links); no question about the work asked in the chat.

## Rules
- Never write the live Deck in a test; tests set `DECK_HOME=<scratch copy>` and `USUAL_ANSWERS=<scratch copy>`.
- Plan mode never builds the product, pushes, merges or restarts. It may write plan files, cards and pictures.
- Replies name cards by what they are in plain words, never by number. Once Jog is live it carries the
  links and next-step choices and the reply is just the one line.
- Helpers and build parts don't run plan mode; they do their job and report.
