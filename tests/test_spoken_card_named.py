"""Numbers in their talk that name a card on the Deck, with the words said after them.

The sorter's safety net (Astra's check 4, 7 Dec 2026): "Question one zero three two. A."
is no answer to the strict reader, yet he answered a card. :func:`spoken_cards.named`
finds every number that reads as a card on the Deck, whatever punctuation is around it,
so those words can be passed to a chat that reads them. It has no answer in it: nothing
it finds can be written on a card.
"""

from __future__ import annotations

import dataclasses

import pytest

from claude_discord import spoken_cards
from claude_discord.spoken_cards import named

DECK = {"q605", "q627", "q640", "q1007", "q1032", "q1081", "q6207", "q631"}


def _named(text: str) -> list[tuple[tuple[str, ...], str, str]]:
    """(cards, the number as said, the words after it) for each number found."""
    return [
        (m.cards, text[m.start : m.end], text[m.after : m.upto])
        for m in named(text, exists=DECK.__contains__)
    ]


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("One zero zero seven. Sure.", [(("q1007",), "One zero zero seven", "Sure")]),
        ("Question one zero three two. A. And then", [(("q1032",), "one zero three two", "A")]),
        ("Ten eighty one! B, I think. Next", [(("q1081",), "Ten eighty one", "B, I think")]),
        ("so six oh five? Yeah.", [(("q605",), "six oh five", "Yeah")]),
        ("Card 640. The second one.", [(("q640",), "640", "The second one")]),
        ("(1032) - A", [(("q1032",), "1032", "A")]),
        ("six hundred thirty one. Yes.", [(("q631",), "six hundred thirty one", "Yes")]),
        ("and that is 627", [(("q627",), "627", "")]),
    ],
)
def test_a_number_that_names_a_card_is_found_with_the_words_after_it(
    text: str, want: list[tuple[tuple[str, ...], str, str]]
) -> None:
    assert _named(text) == want


def test_a_number_that_reads_as_two_cards_names_both() -> None:
    assert _named("Six twenty seven. Yes.") == [(("q627", "q6207"), "Six twenty seven", "Yes")]


def test_the_words_after_stop_at_the_sentence_end_or_eight_words() -> None:
    text = "Six forty. I think we go with the second one for now, and then the rest. Next."
    ((_, _, after),) = _named(text)
    assert after == "I think we go with the second one"


@pytest.mark.parametrize(
    "text",
    [
        "six forty one. Sure.",  # card 641 is not on the Deck
        "five hundred for Dana. Sure.",  # money
        "one two three four five. Yes.",  # too long to be a card
        "It was $1,640. Yes.",  # part of a bigger written number
        "at 6:40. Yes.",
        "on 12/07/1032. Yes.",
        "version 6.640. Yes.",
        "call 555 1032. Yes.",  # written numbers side by side
        "sixty. Yes.",
    ],
)
def test_other_numbers_name_no_card(text: str) -> None:
    assert _named(text) == []


def test_what_it_finds_holds_no_answer() -> None:
    """Nothing to save: a find is a place in their words and card numbers, no option."""
    fields = {f.name for f in dataclasses.fields(spoken_cards.Named)}
    assert fields == {"cards", "start", "end", "after", "upto"}


@pytest.mark.parametrize(
    "text",
    ["One zero zero seven. Sure.", "Question one zero three two. A.", "Six twenty seven. Yes."],
)
def test_the_saving_reader_still_finds_nothing_in_them(text: str) -> None:
    assert spoken_cards.find(text, exists=DECK.__contains__) == []
    assert spoken_cards.only_answers(text, exists=DECK.__contains__) is None
