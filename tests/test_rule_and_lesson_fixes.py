"""The words the bot gives chats follow Casey's current rules (build 20261207-0806).

Their cards: Ultraplan replies are one line saying where each piece went plus the
bold cards-waiting line, choices live in Jog (q396); a one-question chat closes
after handing on what it learned, one he may still reply in stays open (q395);
no "still working" posts (q439); plain words, file:line only in notes (q445);
after a summary squish keep going on approved work (q446). Ultraplan's hint
carries the Lessons section of the bot's AGENTS.md.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from claude_discord import ultraplan
from claude_discord.close_hint import build_close_hint
from claude_discord.cogs._run_helper import _POST_COMPACT_GUARDRAIL
from claude_discord.session_family import build_child_hint
from claude_discord.ultraplan import build_ultraplan_hint, lessons_section

REPO_AGENTS = Path(__file__).resolve().parents[1] / "AGENTS.md"


def _lesson_lines(text: str) -> list[str]:
    section = text.split("\n## Lessons\n", 1)[1].split("\n## ", 1)[0]
    return [ln for ln in section.splitlines() if ln.startswith("- ")]


def test_ultraplan_reply_is_one_line_plus_the_cards_waiting_line() -> None:
    hint = build_ultraplan_hint(thread_id=1)
    assert "one line" in hint and "where each piece went" in hint
    assert "**🟡 N cards waiting on the Deck**" in hint
    assert "no closing question" in hint.lower()
    assert "Jog" in hint


def test_ultraplan_hint_has_the_quiet_and_plain_words_line() -> None:
    hint = build_ultraplan_hint(thread_id=1)
    assert "still working" in hint
    assert "plain words" in hint and "file:line" in hint and "notes" in hint


def test_close_hint_closes_one_question_chats_after_handing_on() -> None:
    hint = build_close_hint(thread_id=7, actor_id=42)
    assert "one job" in hint and "hand what it learned" in hint
    assert "may still reply" in hint and "leave it open" in hint
    assert "never close one unasked" not in hint


def test_close_hint_has_the_quiet_and_plain_words_line() -> None:
    hint = build_close_hint(thread_id=7, actor_id=42)
    assert "still working" in hint
    assert "plain words" in hint and "file:line" in hint and "notes" in hint


def test_helper_without_close_on_done_follows_the_same_close_rule() -> None:
    hint = build_child_hint(parent_id=1, thread_id=2, parent_title=None, close_on_done=False)
    assert "Close only when the person asks" not in hint
    assert "may still reply" in hint


def test_after_a_summary_squish_keep_going_on_approved_work() -> None:
    text = _POST_COMPACT_GUARDRAIL
    assert "keep going" in text and "approved" in text
    for word in ("sending", "publishing", "deleting"):
        assert word in text
    assert "fresh authorization" not in text


def test_lessons_are_off_unless_turned_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CCDB_ULTRAPLAN_LESSONS_FILE", raising=False)
    assert lessons_section() == ""
    assert "## The bot's lessons" not in build_ultraplan_hint(thread_id=1)


def test_cut_keeps_the_newest_by_date_not_by_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    newest_top = "- 2026-12-09 (Casey): the newest lesson, written at the top"
    old = "".join(f"- 2026-11-{1 + i % 28:02d} old lesson {i:04d} {'x' * 80}\n" for i in range(200))
    mid = "- 8 Dec 2026 (Casey): day-first date style\n"
    f = tmp_path / "AGENTS.md"
    f.write_text(
        "# x\n\n## Rules\n- not a lesson\n\n## Lessons\n" + newest_top + "\n" + old + mid,
        encoding="utf-8",
    )
    monkeypatch.setenv("CCDB_ULTRAPLAN_LESSONS_FILE", str(f))
    got = lessons_section()
    assert len(got) <= 8000
    assert newest_top in got and "day-first date style" in got
    assert "not a lesson" not in got
    assert "old lesson 0000 " not in got  # an oldest-dated one was dropped
    # newest last, so the header "newest last; newest wins" is true
    assert got.rstrip().endswith(newest_top)
    assert newest_top in build_ultraplan_hint(thread_id=1)


def test_lessons_stop_at_the_next_heading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "AGENTS.md"
    f.write_text("## Lessons\n- keep me\n  and my second line\n\n## Later\n- not me\n")
    monkeypatch.setenv("CCDB_ULTRAPLAN_LESSONS_FILE", str(f))
    got = lessons_section()
    assert "keep me\n  and my second line" in got and "not me" not in got


def test_lessons_off_or_missing_adds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_LESSONS_FILE", "off")
    assert lessons_section() == ""
    assert "## The bot's lessons" not in build_ultraplan_hint(thread_id=1)
    monkeypatch.setenv("CCDB_ULTRAPLAN_LESSONS_FILE", str(tmp_path / "nope.md"))
    assert lessons_section() == ""
    assert ultraplan.build_ultraplan_hint(thread_id=1)
