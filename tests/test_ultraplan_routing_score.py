"""Scoring the Ultraplan sorter against Casey's labelled history (offline, no model)."""

from __future__ import annotations

from claude_discord.ultraplan_routing_score import Outcome, score, tokens_for
from claude_discord.ultraplan_sorters import CARD, HERE, REPEAT, SEND, Piece


def _p(kind: str, folder: str, project: str = "") -> Piece:
    return Piece(1, 0, kind, project or folder.rsplit("/", 1)[-1], folder, "words")


def test_tokens_name_where_each_piece_went() -> None:
    planned = [
        _p(HERE, "here", "here"),
        _p(SEND, "/home/x/blue-harbor"),
        _p(CARD, "deck", "widgetco"),
        _p(REPEAT, "deck", "said again"),
    ]
    got = tokens_for(planned, [{"message": 7, "folder": "/home/x/blue-harbor"}])
    assert got == {"here", "blue-harbor", "card:widgetco", "repeat", "undo:blue-harbor"}


def test_score_counts_exact_pieces_leaks_drops_and_failures() -> None:
    outcomes = [
        Outcome(1, {"here"}, {"here"}),  # right
        Outcome(2, {"here"}, {"here", "blue-harbor"}),  # bot talk leaked to Blue Harbor
        Outcome(3, {"blue-harbor", "here"}, {"card:blue-harbor", "here"}),  # asked, not dropped
        Outcome(4, {"widgetco", "here"}, {"here"}, failed=True),  # dropped Widgetco
        Outcome(5, {"blue-harbor"}, {"blue-harbor", "repeat"}),  # a said-again card is harmless
    ]
    s = score(outcomes)
    assert (s.total, s.exact) == (5, 2)
    assert (s.piece_hits, s.piece_total) == (5, 7)
    assert (s.kept, s.bot_only) == (1, 2)
    assert s.whole == 4
    assert s.failed == 1
    assert [o.id for o in s.misses] == [2, 3, 4]


def test_pulling_back_a_deck_card_moves_no_words_so_it_scores_nothing() -> None:
    # freeze() only pulls back pieces that were SENT; a card's "deck" folder has none.
    assert tokens_for([_p(HERE, "here", "here")], [{"message": 3, "folder": "deck"}]) == {"here"}
