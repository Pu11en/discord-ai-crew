"""Deck safety net, strict mode (CCDB_DECK_NET_STRICT, 7 Dec 2026 evening build).

Casey (q1187 A, problems 1 and 2): "Junk cards copied from chat replies (a bare link, a
question already answered)" and "Cards landing on the wrong project's tab". Their need:
the Deck only shows real questions for them, on the right project's tab.

With the flag on the net skips a bare link, a quoted or self-answered line, a question
already on the tab (open or answered), and every Ultrabuild part, check or merge chat;
a chat watches the tabs of the projects inside its folder, so a chat working from the
folder that holds all projects (where Ultraplan keeps its "which project?" cards) no
longer copies onto that tab what it already put on the project's own tab.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from claude_discord import deck_net
from claude_discord.cogs import _run_helper
from claude_discord.deck_cards import DeckWriter
from claude_discord.deck_status import deck_key, project_root
from claude_discord.goal_card import GoalCard
from tests.test_deck_cards import FAKE_SERVER
from tests.test_deck_net import THREAD_URL, _config, _processor

#: Real lines the net turned into cards on the live Deck (6-7 Dec), read-only copies.
LIVE_BARE_LINKS = [
    "https://meet.example.com/demo",  # widgetco q1088, sunny-rentals q1090
    "Their audit link: https://acmeco.com/a/sign-shop",  # q672
    "Sources: [YouTube spam policy](https://support.google.com/youtube/answer/2801973), "
    "[Twitch raid tools](https://help.twitch.tv/s/article/how-to-use-raids)",  # q637
    "Your public copy is live: https://github.com/Pu11en/discord-ai-crew",  # q997
    "The Widgetco meeting link is https://meet.example.com/demo",  # q1092
]
LIVE_QUOTED = [
    '"How did you hear about us?',  # acme-business q856: a form field, not asked of them
    "Subject: Re: A quick call this week?",  # sunny-rentals q1089 and again q1178
]
LIVE_REAL = [
    "Which chat or website was it for?",  # q1022
    "Is the BH Bot making changes when you schedule?",  # q1086
    "Which email Morgan gets: only the business's own public email, or the owner's too.",
]


@pytest.fixture
def strict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(deck_net.STRICT_ENV, "on")


@pytest.fixture
def writer(tmp_path: Path) -> DeckWriter:
    server = tmp_path / "server.py"
    server.write_text(FAKE_SERVER)
    home = tmp_path / "deck-home"
    home.mkdir()
    return DeckWriter(home=home, server=server, node=sys.executable)


@pytest.fixture
def folder(tmp_path: Path) -> str:
    path = tmp_path / "acme-email"
    path.mkdir()
    return str(path)


def _tab(writer: DeckWriter, folder: str | Path) -> list[dict]:
    tab = writer.home / "sessions" / deck_key(project_root(folder))
    if not tab.is_dir():
        return []
    return [
        q
        for s in sorted(tab.iterdir())
        for q in json.loads((s / "state.json").read_text())["questions"]
    ]


def _card(title: str) -> dict[str, object]:
    return {"title": title, "body": "b", "options": [{"k": "A", "text": "Yes"}], "status": "open"}


def _answer_all(writer: DeckWriter, folder: str | Path) -> None:
    tab = writer.home / "sessions" / deck_key(project_root(folder))
    for state_file in tab.rglob("state.json"):
        state = json.loads(state_file.read_text())
        for q in state["questions"]:
            q["status"] = "answered"
            q["answer"] = {"kind": "option", "option": "A"}
        state_file.write_text(json.dumps(state))


def _net(writer: DeckWriter, folder: str, text: str) -> str | None:
    before = deck_net.tab_fingerprint(writer, folder)
    return deck_net.ensure_on_deck(writer, folder, before=before, text=text, thread_url=None)


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def _repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git("init", "-q", "-b", "main", cwd=path)
    (path / "README.md").write_text("x\n")
    _git("add", "README.md", cwd=path)
    _git("commit", "-q", "-m", "first", cwd=path)
    return path


# -- what counts as an ask ----------------------------------------------------------------


class TestStrictAsks:
    @pytest.mark.parametrize("text", LIVE_BARE_LINKS + ["Here's the preview: https://x.io/p?"])
    def test_a_bare_link_is_not_an_ask(self, strict: None, text: str) -> None:
        assert deck_net.ask_lines(text) == []

    @pytest.mark.parametrize("text", LIVE_QUOTED)
    def test_a_quoted_line_is_not_an_ask(self, strict: None, text: str) -> None:
        assert deck_net.ask_lines(text) == []

    @pytest.mark.parametrize(
        "text",
        [
            "Why did it stop? Because the key ran out.",
            "What changed? Answer: only the footer.",
            "## What's next?",
        ],
    )
    def test_a_self_answered_or_heading_line_is_not_an_ask(self, strict: None, text: str) -> None:
        assert deck_net.ask_lines(text) == []

    @pytest.mark.parametrize(
        "text",
        [
            *LIVE_REAL,
            "Drafts are ready. Should I send them tomorrow?",
            "**Which subject line do you like?**",
            "I need you to approve the price change.",
            "Preview: https://x.io/p (want it live tonight?)",
            "Should I send it? I'd send it tomorrow.",
        ],
    )
    def test_real_questions_still_count(self, strict: None, text: str) -> None:
        assert deck_net.ask_lines(text)

    @pytest.mark.parametrize("text", [LIVE_BARE_LINKS[0], LIVE_QUOTED[1]])
    def test_flag_off_keeps_the_old_rules(self, text: str) -> None:
        assert deck_net.ask_lines(text)

    def test_only_the_question_sentences_are_kept(self, strict: None) -> None:
        text = "The draft is up: https://x.io/d\nSubject: Re: Lunch?\nShould I send it now?"
        assert deck_net.ask_lines(text) == ["Should I send it now?"]


# -- works when: a scratch Deck, flag on -------------------------------------------------


class TestScratchDeck:
    def test_a_reply_whose_only_question_is_a_bare_link_adds_no_card(
        self, strict: None, writer: DeckWriter, folder: str
    ) -> None:
        text = "Done, the meeting is booked.\nhttps://meet.example.com/demo"
        assert _net(writer, folder, text) is None
        assert _tab(writer, folder) == []

    def test_repeating_an_answered_cards_title_adds_no_card(
        self, strict: None, writer: DeckWriter, folder: str
    ) -> None:
        writer.add_cards(folder, [_card("Send the follow-up to Mark today?")], topic="t")
        _answer_all(writer, folder)
        assert _net(writer, folder, "**Send the follow-up to Mark today?**") is None
        assert len(_tab(writer, folder)) == 1

    def test_repeating_an_open_cards_title_adds_no_card(
        self, strict: None, writer: DeckWriter, folder: str
    ) -> None:
        writer.add_cards(folder, [_card("Send it?")], topic="t")
        assert _net(writer, folder, "Send it?") is None
        assert len(_tab(writer, folder)) == 1

    def test_a_real_question_adds_exactly_one_card(
        self, strict: None, writer: DeckWriter, folder: str
    ) -> None:
        text = "I fixed the lobby. All tests pass.\n\nShould I put it live tonight?"
        assert _net(writer, folder, text) is not None
        assert [c["title"] for c in _tab(writer, folder)] == ["Should I put it live tonight?"]

    def test_an_answered_ask_is_dropped_and_the_new_one_carded(
        self, strict: None, writer: DeckWriter, folder: str
    ) -> None:
        writer.add_cards(folder, [_card("Send it?")], topic="t")
        _answer_all(writer, folder)
        assert _net(writer, folder, "Send it? And which logo do you like?") is not None
        cards = _tab(writer, folder)
        assert [c["title"] for c in cards] == ["Send it?", "And which logo do you like?"]
        assert "Send it?" not in cards[1]["body"]

    def test_flag_off_still_cards_a_repeat_of_an_answered_card(
        self, writer: DeckWriter, folder: str
    ) -> None:
        writer.add_cards(folder, [_card("Send it?")], topic="t")
        _answer_all(writer, folder)
        assert _net(writer, folder, "Send it?") is not None
        assert len(_tab(writer, folder)) == 2


# -- works when: Ultrabuild part, check and merge chats ---------------------------------


class _Store:
    """The settings store, holding one build record the way Ultrabuild saves it."""

    def __init__(self, thread_ids: dict[str, int | None]) -> None:
        part = {"name": "p", "goal": "g", "works_when": ["w"], **thread_ids}
        build = {"id": "b1", "title": "t", "project_dir": "/x", "planning_thread_id": 1}
        self.data = {
            "ultrabuild:index": json.dumps(["b1"]),
            "ultrabuild:build:b1": json.dumps({**build, "parts": [part]}),
        }

    async def get(self, key: str, *, default: str | None = None) -> str | None:
        return self.data.get(key, default)


@pytest.fixture
def deck_env(writer: DeckWriter, monkeypatch: pytest.MonkeyPatch) -> DeckWriter:
    monkeypatch.setenv("CCDB_DECK_HOME", str(writer.home))
    monkeypatch.setenv("CCDB_DECK_SERVER", str(writer.server))
    monkeypatch.setenv("CCDB_DECK_NODE", sys.executable)
    return writer


def _build_chat(folder: str, role: str) -> object:
    config = _config(folder)
    config.backend_settings = SimpleNamespace(repo=_Store({role: 4242}))  # type: ignore[assignment]
    return config


class TestBuildChats:
    @pytest.mark.parametrize("role", ["thread_id", "check_thread_id", "merge_thread_id"])
    async def test_a_build_chat_adds_no_card(
        self, strict: None, folder: str, deck_env: DeckWriter, role: str
    ) -> None:
        config = await _run_helper._deck_net_snapshot(_build_chat(folder, role))  # type: ignore[arg-type]
        await _run_helper._deck_net_finish(config, _processor("Should I merge it now?"))
        assert _tab(deck_env, folder) == []

    async def test_a_build_chat_gets_no_deck_line(
        self, strict: None, folder: str, deck_env: DeckWriter, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        card = GoalCard("purpose", "scope", "done")
        monkeypatch.setattr(_run_helper, "load_goal_card", AsyncMock(return_value=card))
        hints = await _run_helper._dynamic_hints(_build_chat(folder, "thread_id"))  # type: ignore[arg-type]
        assert "deck" not in hints

    async def test_a_project_chat_beside_a_build_still_gets_its_card(
        self, strict: None, folder: str, deck_env: DeckWriter
    ) -> None:
        config = _config(folder)
        config.backend_settings = SimpleNamespace(repo=_Store({"thread_id": 99}))  # type: ignore[assignment]
        config = await _run_helper._deck_net_snapshot(config)
        await _run_helper._deck_net_finish(config, _processor("Should I merge it now?"))
        assert [c["title"] for c in _tab(deck_env, folder)] == ["Should I merge it now?"]

    async def test_flag_off_a_build_chat_is_treated_as_before(
        self, folder: str, deck_env: DeckWriter
    ) -> None:
        config = await _run_helper._deck_net_snapshot(_build_chat(folder, "thread_id"))  # type: ignore[arg-type]
        await _run_helper._deck_net_finish(config, _processor("Should I merge it now?"))
        assert len(_tab(deck_env, folder)) == 1


# -- works when: the right project's tab --------------------------------------------------


class TestRightTab:
    async def test_a_worktree_outside_the_project_files_on_the_projects_tab(
        self, strict: None, tmp_path: Path, deck_env: DeckWriter
    ) -> None:
        project = _repo(tmp_path / "projects" / "widgetco")
        worktree = tmp_path / ".local" / "state" / "ccdb" / "ultrabuild" / "b1" / "logo"
        _git("worktree", "add", "-q", "-b", "logo", str(worktree), cwd=project)
        config = await _run_helper._deck_net_snapshot(_config(str(worktree)))
        await _run_helper._deck_net_finish(config, _processor("Which logo do you like?"))
        assert [c["title"] for c in _tab(deck_env, project)] == ["Which logo do you like?"]
        tabs = sorted(p.name for p in (deck_env.home / "sessions").iterdir())
        assert tabs == [deck_key(project)], "one tab: the project's, never the worktree's"
        assert "widgetco" in _tab(deck_env, project)[0]["body"].splitlines()[0]


class TestRealWrongTabCase:
    """Replay of the live Deck, 7 Dec: the chat making the public copy of the bot.

    It worked from the folder that holds every project (no git there) and put its own
    cards on the Discord Bot's tab (q950-q952 "What should the public copy ... be called",
    q996 "Your public bot copy is live"). In the same turns the net copied "which AI it
    works with" (q958) and "Your public copy is live: <link>" (q997) onto the folder's
    own tab: the one where Ultraplan keeps its "which project?" cards.
    """

    @pytest.fixture
    def live(self, tmp_path: Path, writer: DeckWriter) -> SimpleNamespace:
        umbrella = tmp_path / "projects"
        bot = _repo(umbrella / "discord-ai-crew")
        _repo(umbrella / "widgetco")
        writer.add_cards(str(umbrella), [_card("Which project is this for?")], topic="which?")
        _answer_all(writer, umbrella)
        writer.add_cards(str(bot), [_card("Older bot card?")], topic="bot")
        return SimpleNamespace(umbrella=str(umbrella), bot=str(bot))

    def _turn(
        self, writer: DeckWriter, live: SimpleNamespace, cards: list[str], reply: str
    ) -> None:
        before = deck_net.tab_fingerprint(writer, live.umbrella)
        writer.add_cards(live.bot, [_card(t) for t in cards], topic="bot")  # the chat's own
        deck_net.ensure_on_deck(
            writer, live.umbrella, before=before, text=reply, thread_url=THREAD_URL
        )

    def _replay(self, writer: DeckWriter, live: SimpleNamespace) -> None:
        self._turn(
            writer,
            live,
            [
                "What should the public copy of your Discord bot be called on GitHub?",
                "Who is the public copy of your Discord bot for?",
            ],
            "Three things on the Deck for the public copy:\n- its name\n- who it's for\n"
            "- which AI it works with",
        )
        self._turn(
            writer,
            live,
            ["Your public bot copy is live: github.com/Pu11en/discord-ai-crew"],
            "Your public copy is live: https://github.com/Pu11en/discord-ai-crew",
        )

    def test_as_it_happened_with_the_flag_off(
        self, writer: DeckWriter, live: SimpleNamespace
    ) -> None:
        self._replay(writer, live)
        copies = [c["title"] for c in _tab(writer, live.umbrella)][1:]
        assert copies == [
            "which AI it works with",
            "Your public copy is live: https://github.com/Pu11en/discord-ai-crew",
        ]

    def test_strict_the_cards_stay_on_the_bots_tab_only(
        self, strict: None, writer: DeckWriter, live: SimpleNamespace
    ) -> None:
        self._replay(writer, live)
        assert [c["title"] for c in _tab(writer, live.umbrella)] == ["Which project is this for?"]
        assert [c["title"] for c in _tab(writer, live.bot)] == [
            "Older bot card?",
            "What should the public copy of your Discord bot be called on GitHub?",
            "Who is the public copy of your Discord bot for?",
            "Your public bot copy is live: github.com/Pu11en/discord-ai-crew",
        ]

    def test_strict_a_project_inside_is_watched_but_a_lookalike_name_is_not(
        self, strict: None, writer: DeckWriter, live: SimpleNamespace, tmp_path: Path
    ) -> None:
        lookalike = _repo(tmp_path / "projects-old")
        before = deck_net.tab_fingerprint(writer, live.umbrella)
        writer.add_cards(str(lookalike), [_card("Elsewhere?")], topic="other")
        card = deck_net.ensure_on_deck(
            writer, live.umbrella, before=before, text="Which chat was it for?", thread_url=None
        )
        assert card is not None, "a folder that only starts with the same name is not inside"

    def test_strict_a_project_chat_still_watches_only_its_own_tab(
        self, strict: None, writer: DeckWriter, live: SimpleNamespace
    ) -> None:
        before = deck_net.tab_fingerprint(writer, live.bot)
        writer.add_cards(live.umbrella, [_card("Someone else's card?")], topic="which?")
        card = deck_net.ensure_on_deck(
            writer, live.bot, before=before, text="Which name do you like?", thread_url=None
        )
        assert card is not None
        assert _tab(writer, live.bot)[-1]["title"] == "Which name do you like?"
