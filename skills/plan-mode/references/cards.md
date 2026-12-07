# Cards: rules and patterns

## What becomes a card
- Anything the user would care about or notice: what it does, who sees it, money, publishing, client
  systems, looks, wording, names, timing, what counts as done.
- Not a card: routine choices (file names, libraries, test tools). Make them, say them in one line.
- Not a card: things the user hasn't brought up (notes, handoffs and old idea lists alone are no reason),
  things that already exist or were done unless they asked for a change (show them in the reply instead),
  or guesses with no source. Brainstormed cards name their source (SKILL.md 4a).
- Something you assumed that they might notice: an "I assumed" card (A keep it, B alternative, C alternative).
- Permission items (sending, deleting data, paid work, a client's live system) always get a card.

## How a card reads
| Part | Rule | Bad | Good |
|---|---|---|---|
| title | full question about the result, the user's words, never cut | "Pop-up rule?" | "When should the Deck open by itself on your phone?" |
| body | why it matters or how it's tested; never repeats the title | "Decide the pop-up rule." | "You missed 6 cards yesterday. Tested by leaving 5 open for a minute." |
| options | lettered A-D, real alternatives, even for yes/no | "A Yes / B No" | "A Yes, after 3 cards / B Only when you say 'grill me' / C Once each morning" |
| rec | your pick + short why; their usual answer when a usual-answers line matches | | `{"option":"A","why":"You said you want every question at once."}` |
| level | skim / check / careful / yours, with a short reason | | `"careful"`, `"client-facing, close call"` |

No jargon: no "API", "endpoint", "repo", "PR", "cron", "schema". Say what the user sees or gets.

## Patterns
- **Confirm card** (you think you know): A the thing as you understood it / B the main alternative /
  C another real alternative / D drop it. Never only "yes / change / drop".
- **Taste card** (looks, wording, gifts, hooks, names): level `yours`, no ratings, 8-10 varied options
  (different directions, not variations of one). After "none of these": a new approach, not more of the same.
  `rec` names your favourite, but nothing is picked for them unless they say "you pick".
- **Info card** (facts they need): title = the fact in plain words, body = details or a link, one option
  "A: Got it", rec A. At most 4 per round. Info cards never count as waiting.
- **Works-when card** (end flow): title "Works when: <thing they'll see>", body "Test: <what we do and
  what they see>", level `check`, no ratings, options A yes that's it / B change it (say how) / C drop this
  check, plus a real alternative test when there is one.
- **Build-order card** (end flow): title "Build order for <plan>: answering A starts building", body = the
  waves in plain words (what runs at the same time, what goes live together), options A go in this order /
  B go with a named different order / C change the order (say how) / D not yet, more planning.
- **Your-usual card** (matches a line in the usual-answers list): `rec.option` = the usual letter,
  `rec.why` "Your usual: <answer>.", that option's text ends " (your usual)", level `skim`, levelReason
  "your usual answer", unless money, publishing, sending, deleting, a client, works-when or build order
  raises it (references/usual-answers.md). Example: title "How should the bot tell you the bakery site is
  finished?", options A "A ping in the alerts channel and a Jog line (your usual)" / B "A message in the
  build's own thread" / C "A text message to your phone". Never for taste cards.
- **Which-card card**: a spoken answer that matches no card or no letter: title "Which card did you mean
  by '102 A'?", options = the likely cards by title.
- **Near-duplicate**: rewrite the existing card in place (same id), `"updated": true`. Never two cards for
  one decision.
- **New info**: body starts "New info: <what research found>", `"updated": true`, rec may change; if it
  was answered and the new info would change the answer, set `"status": "reopened", "answer": null`.

## After answers arrive
- Each answer may raise new decisions: those become the next round's cards right away.
- Answers that decide something durable (a rule, a name, a done test) go into
  `<project>/.planning/plan-mode/DECISIONS.md` (or the project's existing plan file if it has one).
- A card's answer that changes another card: rewrite that card too (updated), don't leave both standing.
