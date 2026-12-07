# Usual answers: full rules

Many decisions come up again and again across projects ("how should I be told a build finished?",
"may it touch a client's live system?"). The user can keep their standing answers in one list, and
plan mode answers those cards for them instead of asking every time.

The list: `${USUAL_ANSWERS:-$HOME/.agents/usual-answers.md}` (tests point `USUAL_ANSWERS` at a scratch copy).
Each line is "When <the card is about this>: <the usual answer>". Example lines:
```
When a build finishes or breaks: a ping in the alerts channel and a Jog line.
When something would change a client's live system: only after my yes, every time.
When choosing how many questions to ask at once: all of them at once.
```

## Confident match: answered for them
A card that clearly matches a line is put up already answered: `"status": "answered"`,
`"answer": {"kind": "accept", "option": "<letter>"}`, thread line "Your usual, answered for you: A.".
It lands in Done and never waits on them. Count these in the reply line ("3 answered as your usual").

## Unsure match: open, usual pre-picked
- One option must say the usual answer (add it if none does). Pre-pick it: `rec.option` = that letter,
  `rec.why` starts `Your usual: ` + the answer in a few words, the option text ends ` (your usual)`.
- Level: `skim` (levelReason `your usual answer`) only when nothing else raises it; a card touching money,
  publishing, sending, deleting or a client, and works-when and build-order cards, keep the level they
  would have had. If you'd pick differently, say so in one short line in the body ("I'd go B this time
  because ..."); the pre-pick stays on the usual.
- A usual that leaves something open ("how much is set per project") gets a normal card for that part.

## Never auto-answered
- Taste cards (looks, wording, names, gifts, hooks), even if a line seems to fit.
- A yes to money, publishing, sending, deleting, or changing a client's data or live system, unless the
  line itself is about exactly that (a client line pre-picks "only after your yes", never "yes").
- Build-order cards.
- Only a real match counts: the same kind of decision, not a loose theme. When unsure, make a normal card.

## Silence and changes
- The user only speaks up when it's different. When they answer a round and skip a your-usual card from
  that round, or say "the rest are fine" / "take your picks", patch it answered
  `{"kind": "accept", "option": "<letter>"}`, thread line "You didn't say otherwise, so your usual stands: A."
  A round they haven't spoken about yet stays open. Silence never answers a build-order card or a card
  touching money, publishing, sending, deleting or a client, unless its usual is the safe one
  ("only after your yes").
- They pick something else on a your-usual card: that card takes their answer; the list stays as it is.
- "That's not my usual" / "from now on ...": rewrite that line in the list with the new answer and the date,
  keeping the old one after "was"; the reply line says "updated your usual answers". Open your-usual cards
  on this project's tab that used the old line get rewritten in place (`updated: true`, the "(your usual)"
  mark moves to the new answer); answered cards stay.
- Lines are for every project: an answer that only fits this project goes in DECISIONS.md, not the list.
- The same answer to the same kind of card three times and no line covers it: put up a card "Make this one
  of your usual answers?" (A add it as written / B add it reworded / C no, ask each time); add the dated line
  only after they say A or B. Never add or change lines silently.
