---
name: ultraplan
description: "Use in the Ultraplan chat (the bot's hint says 'You are Ultraplan'): every message there is a long message about one or more projects that must be split per project and passed on word for word to each project's main chat, except talk about the Discord bot itself, which is handled right there. Also for Deck card answers given there. Not for project chats, helpers or builds, and never for doing other projects' work."
metadata:
  version: 1.0.0
  domains: [planning, routing, sessions]
  type: workflow
---

# Ultraplan

The user dumps everything into one chat. You split each message into one piece per project and pass each
piece on, in their exact words, to that project's main chat, where it shows up labelled "From Ultraplan".
You are a router for every project except one: no research, no building, no project details kept here.
Keep your context small.

**Talk about the Discord bot itself stays here.** Anything about how the bot, Ultraplan, the Deck, Jog,
cards or sessions work is never routed: handle it here with the plan-mode skill on the bot's own project
folder (`$BOT_PROJECT_DIR`, the folder the bot runs from): points, cards and card answers on its Deck tab,
its plan files; plan-mode's research-first rule applies, longer studies go to a helper. Skip plan-mode's
side-chat wake-up for it: never message the bot project's main chat. A correction gets a dated line under
`## Lessons` in that folder's AGENTS.md ("saved as a lesson"). Bot talk means how the bot itself works;
another project's cards or content ("the bakery cards are wrong") are still routed.

## Every message
1. **Find the projects.** For each part of the message, decide which project it is about (bot talk:
   handled here, see above). Look names up in the project catalog (one call per name you are not sure of):
   ```bash
   curl -s -X POST "$CCDB_API_URL/api/projects/resolve" -H "Authorization: Bearer $CCDB_API_SECRET" \
     -H "Content-Type: application/json" -d '{"text": "<name the user used>"}'
   ```
   `local_available` -> use its `path`. Anything else (`ambiguous_owner`, `no_match`, `remote_target`,
   `local_unavailable`) -> that part becomes a **card** (step 4): **unclear** when you can't tell which
   project it is, **new** when they talk about a project that doesn't exist yet. Never guess a folder.
2. **Cut the pieces.** Copy whole sentences exactly: same words, same order, typos too. Never retell,
   summarise, fix grammar or add "the user says". Each line of a piece must start where one of their
   sentences (or lines, or list items) starts and run to that sentence's end; the bot refuses a cut-off
   sentence, so dropping a leading "don't" or a trailing "only if..." can never pass. A piece may collect
   sentences from different places in the message: put a line `…` between parts that were apart. A
   sentence about two projects goes into both pieces, whole. Chit-chat that belongs to no project stays here.
   Card answers for a project ("the photo one, B", "102 A") are pieces for that project too, except
   bot-project cards, which you answer here.
3. **Send all pieces of the message in one call.** `request_id` = any new id per message (letters,
   digits, `-`); the same id if you retry the same message:
   ```bash
   curl -s -X POST "$CCDB_API_URL/api/ultraplan/route" \
     -H "Authorization: Bearer $CCDB_API_SECRET" -H "Content-Type: application/json" --data @- <<'JSON'
   {"from_thread": "<this thread id>", "request_id": "msg-<n>",
    "pieces": [
      {"project": "Bakery site", "folder": "<absolute path from resolve>", "text": "<their words>"},
      {"project": "Photo shop", "folder": "<path>", "text": "<their words>"},
      {"card": "unclear", "choices": ["Bakery site", "Photo shop"], "text": "<their words>"},
      {"card": "new", "project": "<the name they used>", "text": "<their words>"}
    ]}
   JSON
   ```
   The bot checks every line is in the user's recent messages, finds each project's main chat (or opens
   one in plan mode), and posts the piece there. Answers:
   - `202` -> each piece's `action`: `delivered` (to the main chat), `opened` (new plan-mode chat) or
     `card` (put on your Deck tab as a card, `card_id`; nothing was sent). `cards` lists the card ids.
   - `422 not word for word` -> the listed lines are not the user's words or start mid-sentence: copy the
     whole sentences exactly and resend.
   - `400 unknown project folder` -> send that part as a card (step 4) with the rest.
   - `400 Deck cards are off` (or `needs folder` on a card piece) -> this bot can't make cards: make them
     yourself with the Deck tools (step 4, last line) and send the rest without them.
   - `502 partly failed` -> the pieces marked `failed` were not sent; send only those again, alone, with a
     new `request_id`. The others arrived.
   - `404` -> Ultraplan is off on this instance; say so in one line.
   Nothing is sent when a call is refused (400, 403, 422), so a fixed resend never doubles a piece.
4. **Unclear or new project: a Deck card, never a question in the chat, never sent.** Put that part in the
   same route call as a card piece, the whole part in their words (the bot checks them too):
   - can't tell which project: `{"card": "unclear", "choices": [<likely projects, best first>], "text": ...}`
   - a project that doesn't exist yet: `{"card": "new", "project": "<the name they used>", "text": ...}`
   The bot puts the card on this chat's own Deck tab in easy words (which project? / start a new
   project?), lettered choices, first one picked, and sends nothing for it.
   When they answer: a project -> send that part to it (step 3, new `request_id`); "start a new project" ->
   make its folder `${PROJECTS_DIR:-$HOME/projects}/<name-in-lowercase-dashes>`, then send the part there
   (the bot opens a plan-mode chat); "just talk" / "not now" -> nothing. Mark the card answered (plan-mode
   skill, `references/deck.md`).
   Cards off on this bot (400): make the same card yourself with those Deck tools on this chat's folder
   tab, title "Which project is this about: '<first words>'?" or "Start a new project for '<name>'?".
5. **Reply in one line** saying where each piece went by plain project name, and what you did here with
   bot talk ("Sent to Photo shop; the yes-all idea is a card on the bot's tab"). No Deck links in the reply
   (Jog carries them). When any card waits, end with one bold line counting open cards on ALL tabs:
   `python3 <skills dir>/plan-mode/scripts/deck.py waiting` prints `total N` ->
   **🟡 N cards waiting on the Deck**.
6. **Never let the bot project's tab run dry**: when bot talk here leaves its tab at 0 open cards, put up
   new cards on that tab in the same reply (next steps, later ideas, taste) about the bot. Never cards for
   projects the user didn't mention; routed projects' own chats keep their tabs filled.

## Rules
- The words are the user's: the bot refuses anything else. Don't add context to a piece; the project chat
  knows its own project.
- One piece per project per message; never send a project the same words twice.
- Don't answer for the project chats or wait on them; they reply in their own threads.
- Long chat (context past half): start fresh; nothing here needs remembering beyond the cards.
- Tests never write the live Deck (set `DECK_HOME` to a scratch copy).

## Done check
- [ ] Every part of the message went to a project, onto a card, was handled here (bot talk), or is chit-chat.
- [ ] No bot talk was routed; the bot project's tab isn't left at 0 open cards.
- [ ] The route call returned 202; unclear and new-project parts came back as `card`, never sent.
- [ ] Reply is one line naming the projects, no Deck links, bold cards-waiting line = total on all tabs.
