"""Jog: the card after every reply (folder, story, waiting count, Deck links)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claude_code_core.frontend import NoticeLevel
from claude_discord.deck_status import deck_key
from claude_discord.goal_card import GoalCard
from claude_discord.jog import JogFacts, JogSettings, build_jog_notice, gather_jog_facts


class TestSettings:
    def test_off_by_default(self) -> None:
        assert JogSettings.from_env({}) is None
        assert JogSettings.from_env({"CCDB_DECK_HOME": "/x"}) is None

    @pytest.mark.parametrize("value", ["on", "1", "true", "YES"])
    def test_switch_on(self, value: str) -> None:
        settings = JogSettings.from_env({"CCDB_JOG": value})
        assert settings == JogSettings(deck_home=None, deck_url=None, deck_phone_url=None)

    @pytest.mark.parametrize("value", ["off", "0", "false", "", "maybe"])
    def test_switch_off(self, value: str) -> None:
        assert JogSettings.from_env({"CCDB_JOG": value}) is None

    def test_reads_deck_values(self) -> None:
        settings = JogSettings.from_env(
            {
                "CCDB_JOG": "on",
                "CCDB_DECK_HOME": "~/deck-home",
                "CCDB_DECK_URL": " http://localhost:8793/ ",
                "CCDB_DECK_PHONE_URL": "http://100.1.2.3:8793/?t=abc",
            }
        )
        assert settings is not None
        assert settings.deck_home == Path("~/deck-home").expanduser()
        assert settings.deck_url == "http://localhost:8793/"
        assert settings.deck_phone_url == "http://100.1.2.3:8793/?t=abc"

    @pytest.mark.parametrize(
        "url", ["javascript:alert(1)", "localhost:8793", "ftp://x", "http://a b", "http://x/)y"]
    )
    def test_rejects_unsafe_links(self, url: str) -> None:
        settings = JogSettings.from_env({"CCDB_JOG": "on", "CCDB_DECK_URL": url})
        assert settings is not None and settings.deck_url is None

    def test_repr_hides_phone_link_token(self) -> None:
        settings = JogSettings.from_env(
            {"CCDB_JOG": "on", "CCDB_DECK_PHONE_URL": "http://h:1/?t=secret123"}
        )
        assert "secret123" not in repr(settings)


# -- the card itself -------------------------------------------------------------

COMPUTER = "http://localhost:8793/"
PHONE = "http://100.1.2.3:8793/?t=abc"


def _facts(**overrides: object) -> JogFacts:
    base: dict[str, object] = {
        "folder": "acme-email",
        "about": "Cold emails to local businesses for the audits",
        "goal": "Find out why emails land in spam",
        "now": "emails are landing in spam",
        "last": "testing if the links cause it",
        "next": "read the link test, then plan the fix",
        "waiting": 0,
        "asks_question": False,
        "deck_url": COMPUTER,
        "deck_phone_url": PHONE,
    }
    base.update(overrides)
    return JogFacts(**base)  # type: ignore[arg-type]


class TestCard:
    def test_story_style_one(self) -> None:
        notice = build_jog_notice(_facts(), level=NoticeLevel.SUCCESS, footer="claude | 3.1s")
        assert notice.title == "📁 acme-email"
        lines = (notice.body or "").split("\n\n")
        assert lines[0] == "**Cold emails to local businesses for the audits**"
        assert lines[1] == "**Goal: Find out why emails land in spam**"
        assert lines[2] == "**Where we are:** emails are landing in spam"
        assert lines[3] == "**Last thing done:** testing if the links cause it"
        assert lines[4] == "**Waiting on you: nothing right now**"
        assert lines[5] == "**Next:** read the link test, then plan the fix"
        assert lines[6] == f"**Deck:** [on your computer]({COMPUTER}) · [on your phone]({PHONE})"
        assert notice.footer == "claude | 3.1s"
        assert notice.fields == ()
        assert notice.level is NoticeLevel.SUCCESS

    @pytest.mark.parametrize(
        ("waiting", "asks", "line"),
        [
            (1, False, "**Waiting on you: 1 question on the Deck**"),
            (3, False, "**Waiting on you: 3 questions on the Deck**"),
            (0, True, "**Waiting on you: your answer to the question above**"),
            (None, True, "**Waiting on you: your answer to the question above**"),
            (
                2,
                True,
                "**Waiting on you: your answer to the question above, "
                "and 2 questions on the Deck**",
            ),
        ],
    )
    def test_waiting_line(self, waiting: int | None, asks: bool, line: str) -> None:
        notice = build_jog_notice(
            _facts(waiting=waiting, asks_question=asks), level=NoticeLevel.INFO, footer=""
        )
        assert line in (notice.body or "").splitlines()

    def test_unknown_count_and_no_question_hides_waiting_line(self) -> None:
        notice = build_jog_notice(_facts(waiting=None), level=NoticeLevel.INFO, footer="")
        assert "Waiting on you" not in (notice.body or "")

    def test_lines_with_nothing_true_to_say_are_left_out(self) -> None:
        facts = _facts(about="", goal="", now="", last="", next="", waiting=None)
        facts = JogFacts(**{**facts.__dict__, "deck_url": None, "deck_phone_url": None})
        notice = build_jog_notice(facts, level=NoticeLevel.SUCCESS, footer="claude | 1.0s")
        assert notice.title == "📁 acme-email"
        # Only the goal line stays: a chat without a goal says so (Casey, 4 Dec).
        assert notice.body == "**Goal: none yet, let's plan one**"
        assert notice.footer == "claude | 1.0s"

    def test_goal_text_is_shown_plain(self) -> None:
        notice = build_jog_notice(
            _facts(goal="fix *all* [x](y)"), level=NoticeLevel.INFO, footer=""
        )
        assert "**Goal: fix \\*all\\* \\[x\\]\\(y\\)**" in (notice.body or "").split("\n\n")

    def test_one_deck_link_alone(self) -> None:
        notice = build_jog_notice(_facts(deck_phone_url=None), level=NoticeLevel.SUCCESS, footer="")
        assert f"**Deck:** [on your computer]({COMPUTER})" in (notice.body or "").splitlines()
        assert "phone" not in (notice.body or "")

    def test_no_card_numbers_or_ids_added_by_the_bot(self) -> None:
        body = build_jog_notice(_facts(), level=NoticeLevel.SUCCESS, footer="").body or ""
        assert "Q" not in body.replace("Deck", "")
        assert "#" not in body


# -- gathering real data ----------------------------------------------------------


def _deck(home: Path, folder: Path, statuses: list[str], sid: str = "s1") -> None:
    target = home / "sessions" / deck_key(folder.resolve()) / sid
    target.mkdir(parents=True)
    questions = [{"id": f"q{i}", "status": s} for i, s in enumerate(statuses)]
    (target / "state.json").write_text(json.dumps({"questions": questions}))


class TestGather:
    async def test_reads_folder_card_and_deck(self, tmp_path: Path) -> None:
        home = tmp_path / "deck"
        folder = tmp_path / "work" / "acme-email"
        folder.mkdir(parents=True)
        _deck(home, folder, ["open", "answered", "open"])
        card = GoalCard(
            "Fix spam",
            "s",
            "d",
            done=["spam test", "link test"],
            about="Cold emails",
            now="testing links",
            next="plan the fix",
        )
        settings = JogSettings(deck_home=home, deck_url=COMPUTER, deck_phone_url=PHONE)
        facts = await gather_jog_facts(
            settings, working_dir=str(folder), card=card, asks_question=False
        )
        assert facts == JogFacts(
            folder="acme-email",
            about="Cold emails",
            goal="Fix spam",
            now="testing links",
            last="link test",
            next="plan the fix",
            waiting=2,
            asks_question=False,
            deck_url=COMPUTER,
            deck_phone_url=PHONE,
        )

    async def test_goal_comes_from_purpose_and_about_no_longer_repeats_it(
        self, tmp_path: Path
    ) -> None:
        settings = JogSettings(deck_home=None, deck_url=None, deck_phone_url=None)
        facts = await gather_jog_facts(
            settings,
            working_dir=str(tmp_path),
            card=GoalCard("Fix the login page", "s", "d"),
            asks_question=False,
        )
        assert facts.goal == "Fix the login page"
        assert facts.about == ""
        assert facts.waiting is None and facts.last == ""

    async def test_no_card(self, tmp_path: Path) -> None:
        settings = JogSettings(deck_home=tmp_path / "missing", deck_url=None, deck_phone_url=None)
        facts = await gather_jog_facts(
            settings, working_dir=str(tmp_path), card=None, asks_question=True
        )
        assert facts.folder == tmp_path.name
        assert (facts.about, facts.now, facts.last, facts.next) == ("", "", "", "")
        assert facts.goal == ""
        assert facts.waiting is None and facts.asks_question is True


def test_phone_link_token_never_reaches_agent_processes() -> None:
    from claude_code_core.child_env import strip_transport_credentials

    env = {"CCDB_DECK_PHONE_URL": "http://h:1/?t=secret", "CCDB_DECK_URL": "http://localhost/"}
    assert strip_transport_credentials(env) == {"CCDB_DECK_URL": "http://localhost/"}


# -- review fixes ---------------------------------------------------------------


def test_agent_text_cannot_make_links_or_formatting() -> None:
    notice = build_jog_notice(
        _facts(now="see [Deck](https://evil.example) *now*", about="a_b"),
        level=NoticeLevel.SUCCESS,
        footer="",
    )
    body = notice.body or ""
    assert "[Deck](https://evil" not in body
    assert "\\[Deck\\]\\(https://evil.example\\) \\*now\\*" in body
    assert body.splitlines()[0] == "**a\\_b**"


def test_long_folder_name_fits_discord_title() -> None:
    notice = build_jog_notice(_facts(folder="x" * 400), level=NoticeLevel.SUCCESS, footer="")
    assert len(notice.title or "") == 256


async def test_slow_folder_read_gives_up(tmp_path: Path, monkeypatch) -> None:
    import time

    import claude_discord.jog as jog

    monkeypatch.setattr(jog, "GATHER_TIMEOUT_S", 0.05)
    monkeypatch.setattr(jog, "_project_and_count", lambda *_: time.sleep(0.5) or ("x", 0))
    settings = JogSettings(deck_home=None, deck_url=None, deck_phone_url=None)
    with pytest.raises(TimeoutError):
        await gather_jog_facts(settings, working_dir=str(tmp_path), card=None, asks_question=False)


def test_story_lines_have_a_blank_line_between_them_and_bold_labels() -> None:
    """Casey (4 Dec 2026): line spaces so Jog is easier to read, and more bold."""
    body = build_jog_notice(_facts(), level=NoticeLevel.SUCCESS, footer="").body or ""
    blocks = body.split("\n\n")
    assert len(blocks) >= 4 and all(block.strip() for block in blocks)
    assert blocks[0].startswith("**") and blocks[0].endswith("**"), "what it is: bold"
    assert any(block.startswith("**Deck:**") for block in blocks)


class TestNextChoices:
    def test_choices_show_as_one_line_each_after_next(self) -> None:
        body = (
            build_jog_notice(
                _facts(choices=("Fix the spam test", "Plan the fix")),
                level=NoticeLevel.SUCCESS,
                footer="",
            ).body
            or ""
        )
        lines = body.split("\n\n")
        at = lines.index("**Next:** read the link test, then plan the fix")
        assert lines[at + 1] == "**Next choices:**\n• Fix the spam test\n• Plan the fix"

    def test_no_choices_no_line(self) -> None:
        body = build_jog_notice(_facts(), level=NoticeLevel.SUCCESS, footer="").body or ""
        assert "Next choices" not in body

    def test_choices_are_shown_as_written(self) -> None:
        body = (
            build_jog_notice(
                _facts(choices=("[click](http://x)",)), level=NoticeLevel.SUCCESS, footer=""
            ).body
            or ""
        )
        assert "• \\[click\\]\\(http://x\\)" in body

    async def test_gather_reads_choices_from_the_card(self, tmp_path) -> None:
        from claude_discord.goal_card import GoalCard

        settings = JogSettings(deck_home=None, deck_url=None, deck_phone_url=None)
        facts = await gather_jog_facts(
            settings,
            working_dir=str(tmp_path),
            card=GoalCard("p", "s", "d", choices=["a", "b"]),
            asks_question=False,
        )
        assert facts.choices == ("a", "b")
