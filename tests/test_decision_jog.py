"""Jog shows how many of Casey's yeses are not built yet (q886 A, 7 Dec).

The bot's own main chat and Ultraplan read the decision store on every Jog: build
decisions still decided or building count; preference/info/deferred and built/checked
ones do not. Answered Deck cards the store has never seen are recorded once as waiting
to be sorted and counted on their own line. Other projects' chats keep their Jog.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_code_core.frontend import NoticeLevel
from claude_discord.cogs import event_processor
from claude_discord.cogs.event_processor import _jog_notice
from claude_discord.cogs.run_config import RunConfig
from claude_discord.database.decision_repo import DecisionRepository
from claude_discord.deck_status import deck_key, project_root
from claude_discord.goal_card import GoalCard
from claude_discord.jog import JogFacts, fit_body

ULTRAPLAN = 4242
MAIN_CHAT = 5151

SEED = [
    ("q1", "Saved messages survive a restart", "build", "decided"),
    ("q2", "Jog after every reply", "build", "building"),
    ("q3", "Deck shows card ids", "build", "built"),
    ("q4", "Rules file trimmed", "build", "checked"),
    ("q5", "Short replies", "preference", "decided"),
    ("q6", "Bot runs on one computer", "info", "decided"),
    ("q7", "Voice later", "deferred", "decided"),
]


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def bot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A scratch bot repo, its Deck tab (q1..q7 answered) and a data root, all offline."""
    repo = tmp_path / "discord-ai-crew"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(
        repo,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "x",
    )
    seed = tmp_path / "seed.json"
    seed.write_text(
        json.dumps(
            {
                "cards": [
                    {"id": c, "title": t, "kind": k, "state": s, "evidence": "fixture"}
                    for c, t, k, s in SEED
                ]
            }
        ),
        encoding="utf-8",
    )
    deck = tmp_path / "deck-home"
    session = deck / "sessions" / deck_key(project_root(repo)) / "20261207-0800"
    session.mkdir(parents=True)
    questions = [{"id": c, "title": t, "status": "answered"} for c, t, _, _ in SEED]
    questions.append({"id": "q8", "title": "Still open", "status": "open"})
    state = {"project": str(repo), "questions": questions}
    (session / "state.json").write_text(json.dumps(state), encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    other = tmp_path / "blue-harbor"
    other.mkdir()
    monkeypatch.setenv("CCDB_JOG", "on")
    monkeypatch.setenv("CCDB_DECISIONS_JOG", "on")
    monkeypatch.setenv("CCDB_DECK_HOME", str(deck))
    monkeypatch.setenv("CCDB_DECISIONS_REPO", str(repo))
    monkeypatch.setenv("CCDB_DECISIONS_SEED", str(seed))
    monkeypatch.setenv("CCDB_DATA_ROOT", str(data))
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN))
    store = DecisionRepository(str(data / "notifications.db"))
    return SimpleNamespace(
        repo=repo, session=session, state=state, store=store, other=other, tmp=tmp_path
    )


@pytest.fixture(autouse=True)
def goal_card():
    card = GoalCard("purpose", "scope", "done", now="planning")
    with patch("claude_discord.goal_card.load_goal_card", AsyncMock(return_value=card)):
        yield


def _config(working_dir: Path, thread_id: int) -> RunConfig:
    thread = MagicMock(spec=discord.Thread)
    thread.id = thread_id
    runner = MagicMock()
    runner.working_dir = str(working_dir)
    return RunConfig(
        runner=runner,
        prompt="hi",
        thread=thread,
        backend_settings=SimpleNamespace(repo=MagicMock()),  # type: ignore[arg-type]
    )


async def _body(working_dir: Path, thread_id: int) -> str:
    notice = await _jog_notice(_config(working_dir, thread_id), NoticeLevel.SUCCESS, ())
    assert notice is not None
    return notice.body or ""


def _yes_lines(body: str) -> list[str]:
    return [line for line in body.split("\n") if "of your yeses not built yet" in line]


def _unsorted_lines(body: str) -> list[str]:
    return [line for line in body.split("\n") if "not sorted yet" in line]


async def _both(bot: SimpleNamespace) -> tuple[str, str]:
    return await _body(bot.repo, MAIN_CHAT), await _body(bot.tmp, ULTRAPLAN)


def _answer(bot: SimpleNamespace, card: str, title: str) -> None:
    bot.state["questions"].append({"id": card, "title": title, "status": "answered"})
    (bot.session / "state.json").write_text(json.dumps(bot.state), encoding="utf-8")


class TestYesesNotBuilt:
    async def test_main_chat_and_ultraplan_show_one_same_count(self, bot) -> None:
        for body in await _both(bot):
            assert _yes_lines(body) == ["2 of your yeses not built yet"]
            assert _unsorted_lines(body) == []

    async def test_marking_built_lowers_both_counts_by_one(self, bot) -> None:
        await _both(bot)  # first Jog opens the store and loads the seed
        await bot.store.set_state(
            "q2", "built", commit=_git(bot.repo, "rev-parse", "HEAD"), project_root=str(bot.repo)
        )
        for body in await _both(bot):
            assert _yes_lines(body) == ["1 of your yeses not built yet"]

    async def test_decided_to_building_keeps_the_count(self, bot) -> None:
        await _both(bot)
        await bot.store.set_state("q1", "building", project_root=str(bot.repo))
        for body in await _both(bot):
            assert _yes_lines(body) == ["2 of your yeses not built yet"]

    async def test_other_project_chat_keeps_its_jog(self, bot) -> None:
        body = await _body(bot.other, MAIN_CHAT)
        assert _yes_lines(body) == []
        assert _unsorted_lines(body) == []
        assert "**Goal: purpose**" in body

    async def test_off_without_the_switch(self, bot, monkeypatch) -> None:
        monkeypatch.delenv("CCDB_DECISIONS_JOG")
        assert _yes_lines(await _body(bot.repo, MAIN_CHAT)) == []

    async def test_unreadable_store_leaves_the_line_out(self, bot, monkeypatch) -> None:
        async def broken(*_a, **_k):
            raise OSError("disk gone")

        monkeypatch.setattr(event_processor, "_decision_store", broken)
        body = await _body(bot.repo, MAIN_CHAT)
        assert _yes_lines(body) == []
        assert "**Goal: purpose**" in body


class TestNewAnswers:
    async def test_new_answer_recorded_once_and_counted_apart(self, bot) -> None:
        await _both(bot)
        _answer(bot, "q9", "Show yeses in Jog")
        for _ in range(2):
            for body in await _both(bot):
                assert _unsorted_lines(body) == ["1 new answer not sorted yet"]
                assert _yes_lines(body) == ["2 of your yeses not built yet"]
        rows = await bot.store.unclassified()
        assert [r["card_id"] for r in rows] == ["q9"]

    async def test_sorted_as_build_joins_the_backlog(self, bot) -> None:
        await _both(bot)
        _answer(bot, "q9", "Show yeses in Jog")
        await _both(bot)
        await bot.store.add_if_absent("q9", "Show yeses in Jog", "build", "decided", None)
        for body in await _both(bot):
            assert _yes_lines(body) == ["3 of your yeses not built yet"]
            assert _unsorted_lines(body) == []

    @pytest.mark.parametrize("kind", ["preference", "info", "deferred"])
    async def test_sorted_as_not_a_build_stays_out(self, bot, kind) -> None:
        await _both(bot)
        _answer(bot, "q9", "Show yeses in Jog")
        await _both(bot)
        await bot.store.add_if_absent("q9", "Show yeses in Jog", kind, "decided", None)
        for body in await _both(bot):
            assert _yes_lines(body) == ["2 of your yeses not built yet"]
            assert _unsorted_lines(body) == []

    async def test_refreshes_keep_built_and_checked(self, bot) -> None:
        await _both(bot)
        head = _git(bot.repo, "rev-parse", "HEAD")
        await bot.store.set_state("q2", "built", commit=head, project_root=str(bot.repo))
        await bot.store.set_state(
            "q2", "checked", evidence="checker passed", project_root=str(bot.repo)
        )
        for _ in range(3):
            await _both(bot)
        assert (await bot.store.get("q2"))["state"] == "checked"
        assert (await bot.store.get("q3"))["state"] == "built"
        assert (await bot.store.get("q4"))["state"] == "checked"


class TestRendering:
    def _facts(self, **kw) -> JogFacts:
        base = dict(
            folder="discord-ai-crew",
            about="",
            goal="g",
            now="",
            last="",
            next="",
            waiting=None,
            asks_question=False,
            deck_url=None,
            deck_phone_url=None,
        )
        base.update(kw)
        return JogFacts(**base)  # type: ignore[arg-type]

    def test_no_store_no_lines(self) -> None:
        body = fit_body(self._facts())
        assert _yes_lines(body) == [] and _unsorted_lines(body) == []

    def test_zero_is_said_and_plural_unsorted(self) -> None:
        body = fit_body(self._facts(yeses_open=0, yeses_unsorted=3))
        assert _yes_lines(body) == ["0 of your yeses not built yet"]
        assert _unsorted_lines(body) == ["3 new answers not sorted yet"]

    def test_lines_survive_a_tight_card(self) -> None:
        body = fit_body(
            self._facts(now="x" * 5000, busy=("y" * 900,) * 6, yeses_open=4, yeses_unsorted=1)
        )
        assert _yes_lines(body) == ["4 of your yeses not built yet"]
        assert _unsorted_lines(body) == ["1 new answer not sorted yet"]
