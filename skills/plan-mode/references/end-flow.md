# End flow (planning looks done)

When planning looks done, run the end flow instead of asking. The user approves one picture, not 90 cards.
Never leave the Deck empty.

## When to run it
All true: every point in POINTS.md is linked; no card is open; no research is still running that could
change a card. Then run all four steps in one go, without asking.

## 1. Planning-done screen (5-8 plain lines)
Patch the Deck `note` with a plain summary in short lines (the Deck shows line breaks and **bold**; use
both, never one wall of text): the parts, how they fit, what's still to come, what's left for later.
Also compare DECISIONS.md and answered cards with the build parts: anything decided but in no part gets a
line "Decided but not in the build yet: <it>" here and in the reply, then a part or a card asking whether to
leave it out. Leave `finished` unset (it would hide the session from `deck.py find`). Example:
"Planning done. **5 parts**: booking page, reminders, payments, admin list, weekly report.
Customers book on the page, reminders go out the day before, you see everything in the admin list.
**Later**: gift cards. Below: what must work, then the build order."

## 2. Plan map on the project's one canvas
- One diagram canvas per project folder (an Excalidraw file works well); never a separate board per plan,
  never an HTML page or a wordy image.
- Boxes and arrows, 1-4 words per box, colour = who does the step (the user, the bot, a customer, a service).
- Render it and look at the picture before sending: no overlaps, no arrows through text.
- Send the board link, and patch the Deck `canvas` with it so the tab shows it.

## 3. Works-when cards
One card per thing that must work, in terms of what the user sees (see cards.md, works-when pattern).
Usually 5-12. Take them from the user's answers; each body says the test. Done means enough real use and
live break-it tries with nothing the user had to change (how much is set per project), not a fixed number of days.

## 4. Build-order card
One card (see cards.md). Independent parts run at the same time; changes to a shared running service go
live together. **Their answer A (or their chosen order) is the go.** Then, in one message: "The build
started", what runs first, where they'll see progress (Jog, the alerts channel). Hand the plan to the
ultrabuild skill.

## Reply after the end flow
One line + the board link (Deck links live in Jog, not the reply), naming anything decided but not in the
build, then the bold cards-waiting line (total across all tabs), e.g.
"Planning looks done: map on the canvas, 9 works-when cards and the build order on the Deck. Decided but not
in the build yet: the weekly report layout (card up)."

## Later changes (rerun only what changed)
A change after planning-done (a new idea, a changed answer, research that moves something):
1. Add the points; link them.
2. Rewrite only the affected cards in place (`updated: true`), add new ones if needed.
3. Redraw only the affected boxes on the map.
4. Rewrite the works-when and build-order cards it touches (reopened if already answered).
5. One line: what changed and which cards to look at, named in plain words.
If a build is already running, the change becomes cards for the parts it touches; the rest keeps going.
