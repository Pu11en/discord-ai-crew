# Deck: exact commands and card JSON

The Deck is a local question page: a version of [grill-with-ui](https://github.com/jasonku09/grill-with-ui)
extended with a Deck mode (`server.mjs serve --deck`), one tab per project folder. The `deck/` folder in
discord-ai-crew is that version. Every Deck session under the
Deck home (`GRILL_HOME`) shows on its project's tab; a new project's tab appears by itself, no restart.

`D=<skills dir>/plan-mode/scripts/deck.py` below. It runs node with a clean environment (only HOME, PATH,
GRILL_HOME), so no bot or model-provider credentials reach the Deck server.

Settings (environment variables, also read as `CCDB_DECK_*`):
| Variable | Meaning | Default |
|---|---|---|
| `DECK_HOME` | the Deck's home folder (`GRILL_HOME`) | `~/.local/state/deck-home` |
| `DECK_SERVER` | path to the Deck's `server.mjs` | `deck/server.mjs` in the discord-ai-crew repo |
| `DECK_NODE` | node binary | `node` on PATH |
| `DECK_URL` | the Deck's web address (for Jog and notes) | `http://localhost:8793/` |

## Find or make the project's Deck session
Cards belong to the project, not the chat: reuse the project's session; make one only when there is none.
```bash
S=$(python3 $D find <project>)                       # newest unfinished session of that folder, or empty
[ -z "$S" ] && python3 $D new <project> --topic "<project name>: plans" --intent "<one line, the user's words>"
S=$(python3 $D find <project>)
```
`new` runs `server.mjs new` from the project's folder, so the tab is keyed by its git root (a worktree maps
to the main checkout). It prints `{session,key,project,id,...}`. A new tab starts with no cards.
Optional header link to the project's diagram canvas: patch `{"canvas": "<board link>"}`.

## Patch (the only way to change cards)
Write the patch to a temp file, then:
```bash
python3 $D next-id <project> <N>      # reserves N ids across EVERY tab (numbers never repeat); prints the first, e.g. q143
python3 $D patch "$S" /tmp/plan-mode-<project>-<n>.json
# -> {"ok":true,"questions":125,"open":8,"handled":4,"bytes":...}   any error = state.json unchanged
```
Merge rules: top-level keys replace; `questions` merge by `id` (an unknown id needs `round`, `title`,
`rec`); a card's `thread` appends; `null` deletes a key; the server stamps times you leave out.
`round` = one more than the tab's highest round for a new batch of cards (`python3 $D round <project>`).

## Cards waiting on all tabs
`python3 $D waiting` prints open cards per project tab and `total N`; N is the number in the reply's bold
line **🟡 N cards waiting on the Deck**. Info cards (only choice "Got it") are not counted.

## Card JSON
```json
{"questions": [{
  "id": "q143", "round": 28, "deps": [],
  "title": "When a client emails after hours, should the bot answer or wait for you?",
  "body": "Clients have written at night twice this month.\n\nTested by sending a late email to the test inbox.",
  "level": "careful", "levelReason": "client-facing, close call",
  "options": [
    {"k": "A", "text": "Answer right away with a short holding reply", "ratings": {"ux": "good", "correct": "good", "risk": "mixed", "cost": "good"}},
    {"k": "B", "text": "Wait and show it in the morning list", "ratings": {"ux": "mixed", "correct": "good", "risk": "good", "cost": "good"}},
    {"k": "C", "text": "Answer only clients you've marked urgent", "ratings": {"ux": "good", "correct": "mixed", "risk": "good", "cost": "mixed"}}
  ],
  "rec": {"option": "A", "why": "You said clients hate silence."},
  "status": "open", "durable": false, "updated": false
}],
 "agent": {"status": "waiting"},
 "note": "8 cards wait on you. Research on hosting runs in this chat, ~3 min."}
```
- `level`: skim | check | careful | yours (taste / the user's call: no `ratings`). `levelReason` required with level.
- `ratings` per option on axes ux, correct, risk, cost: good | mixed | poor | na.
- Several picks allowed: `"multi": true`, `rec.options: ["A","C"]`.
- Picture on a card: put the file directly in the session folder first, then `"image": "name.png"`.
  `"imageLink": "<url>"` makes clicking the picture open that link (e.g. the diagram board, zoomed to the
  drawing); without it, tapping opens a full-screen zoomable viewer. Remove with `"imageLink": null`.

## Spoken answer patch ("102 A")
```bash
S=$(python3 $D card <project> 102)
```
```json
{"questions": [{"id": "q102", "status": "answered", "answer": {"kind": "option", "option": "A"},
  "thread": [{"who": "agent", "text": "From your voice message: A."}]}]}
```
- Several letters: `"answer": {"kind": "option", "options": ["A","C"]}`.
- The user's own words: `"answer": {"kind": "text", "text": "<their words>"}`.
- "Later" / "skip for now": `"status": "deferred"`. Reopen: `"status": "reopened"`.
- From a side chat: thread text `"From your voice message in the <chat name> chat: A."`.

## Useful reads
```bash
python3 $D open <project>          # id<TAB>title of every open card on the tab
python3 $D url <project>           # the Deck address opened on that project's tab
```

## Scratch Deck for tests (never the live one)
```bash
X=$(mktemp -d)/deck-home
mkdir -p "$X" && cp -r "${DECK_HOME:-$HOME/.local/state/deck-home}/." "$X"/   # copy, never move
export DECK_HOME="$X"                                                          # deck.py now writes only the copy
env -i HOME="$HOME" PATH="$PATH" GRILL_HOME="$X" node "$DECK_SERVER" serve --deck --port 8795 --detach
```
Leave out `--lan` (loopback only). Use a port other than the live Deck's. Stop it afterwards
(`kill <pid from $X/deck-server.json>`).
