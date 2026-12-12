"""Their spoken yes sends the one email waiting for it (``CCDB_ULTRAPLAN_SPOKEN_YES``).

Casey, 7 Dec 2026: Chris's email waited 2 h 40 min through four yeses. "For Castor,
yes. Go ahead and send that email" did not start with a yes word and "Yes pls" had a
word the yes check did not know, so both reached the worker as plain words and its
send check said "not approved". These tests hold the pool's side: a yes scoped to the
project the sorter picked, the read-back of two waiting emails answered by "the first
one", the whole email shown in Ultraplan, and the worker's brief.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from claude_discord.ultraplan_workers import (
    SPOKEN_YES_ENV,
    WorkerPool,
    spoken_yes_enabled,
    worker_brief,
)
from tests.test_ultraplan_workers import Clock, FakeSessions, Posts

ACME = "acme-email-system"
TO = "chris@example.com (Chris, Chris the Computer Guy)"
SUBJECT = "Re: free audit for Chris the Computer Guy"
BODY = "Hi Chris,\n\nHere is your free audit: https://example.com/a/chris\n\nOwner"
SAID_1521 = "For Castor, yes. Go ahead and send that email."
SAID_1647 = "Yes pls"


class StrictDeck:
    """Refuses a card the way the real Deck does: no rec, or a level without its reason."""

    def __init__(self) -> None:
        self.added: list[tuple[str, list[dict[str, Any]], str]] = []

    def add_cards(self, folder, cards, *, topic, extra=None) -> list[str]:
        for card in cards:
            if not isinstance(card.get("rec"), dict):
                raise RuntimeError("grill: patch rejected: needs rec")
            if "level" in card and not str(card.get("levelReason") or "").strip():
                raise RuntimeError("grill: patch rejected: levelReason is required with a level")
        self.added.append((folder, cards, topic))
        return [f"q{1300 + len(self.added)}"]


@pytest.fixture
def spoken(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SPOKEN_YES_ENV, "on")
    monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=vega,acme-email-system=castor")


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, str]:
    out = {}
    for name in (ACME, "blue-harbor"):
        (tmp_path / "p" / name).mkdir(parents=True)
        out[name] = str(tmp_path / "p" / name)
    return out


@pytest.fixture
def pool(tmp_path: Path) -> tuple[WorkerPool, FakeSessions, Posts, Clock, StrictDeck]:
    sessions, posts, clock, deck = FakeSessions(), Posts(), Clock(), StrictDeck()
    made = WorkerPool(sessions, root=str(tmp_path / "state"), post=posts, deck=deck, clock=clock)
    sessions.on_idle = made.on_idle
    return made, sessions, posts, clock, deck


async def _email(pool, folder: str, *, to=TO, subject=SUBJECT, what=BODY) -> tuple[int, str]:
    workers, sessions, _, _, _ = pool
    if not any(s["working_dir"] == folder for s in sessions.started):
        await workers.feed(folder, ACME, "Write Chris their audit email.")
    sid = next(s["sid"] for s in sessions.started if s["working_dir"] == folder)
    asked = await workers.ask(
        sid, kind="yes", title=f"Send this email to {to.split()[0]}?", what=what, to=to,
        subject=subject,
    )  # fmt: skip
    return sid, asked["draft_id"]


def test_off_by_default() -> None:
    assert not spoken_yes_enabled({})
    assert spoken_yes_enabled({SPOKEN_YES_ENV: "on"})


class TestOneEmailWaiting:
    @pytest.mark.parametrize("said", [SAID_1521, SAID_1647])
    async def test_his_exact_words_send_it(self, spoken, pool, folders, said) -> None:
        workers, sessions, _, _, _ = pool
        sid, draft = await _email(pool, folders[ACME])
        assert workers.spoken_yes(folders[ACME], said)
        result = await workers.yes(said, folder=folders[ACME])
        assert result["status"] == "approved"
        assert workers.verify(sid, draft, to=TO, subject=SUBJECT, what=BODY)
        woken_sid, prompt = sessions.messages[-1]
        assert woken_sid == sid and BODY in prompt and draft in prompt
        assert workers.waiting_yeses() == []

    @pytest.mark.parametrize(
        "said",
        [
            "no",
            "No, wait.",
            "wait",
            "hold on",
            "Yes for Vega",
            "For Vega, yes. Go ahead and send that email.",
            "yes but change the subject",
            "yes send it tomorrow",
            "can you send it?",
            "For Castor, yes?",
            "For Castor, change the subject line.",
            "",
        ],
    )
    async def test_no_wait_or_another_project_is_not_a_yes(
        self, spoken, pool, folders, said
    ) -> None:
        workers, sessions, _, _, _ = pool
        sid, draft = await _email(pool, folders[ACME])
        assert not workers.spoken_yes(folders[ACME], said), said
        await workers.yes(said, folder=folders[ACME])
        assert not workers.verify(sid, draft, to=TO, subject=SUBJECT, what=BODY), said
        assert len(workers.waiting_yeses()) == 1

    async def test_a_yes_for_a_project_with_nothing_waiting_approves_nothing(
        self, spoken, pool, folders
    ) -> None:
        workers, _, _, _, _ = pool
        sid, draft = await _email(pool, folders[ACME])
        assert not workers.spoken_yes(folders["blue-harbor"], "yes")
        assert (await workers.yes("yes", folder=folders["blue-harbor"]))["status"] == "none"
        assert not workers.verify(sid, draft, to=TO, subject=SUBJECT, what=BODY)

    async def test_a_changed_recipient_subject_or_body_fails_verify(
        self, spoken, pool, folders
    ) -> None:
        workers, _, _, _, _ = pool
        sid, draft = await _email(pool, folders[ACME])
        await workers.yes(SAID_1647, folder=folders[ACME])
        assert workers.verify(sid, draft, to=TO, subject=SUBJECT, what=BODY)
        assert not workers.verify(sid, draft, to="bob@example.com", subject=SUBJECT, what=BODY)
        assert not workers.verify(sid, draft, to=TO, subject="Re: other", what=BODY)
        assert not workers.verify(sid, draft, to=TO, subject=SUBJECT, what=BODY + " P.S.")


class TestOnlyTheEmailBeingDiscussed:
    """A bare yes is for the email only while it is the newest thing asked there."""

    async def test_after_a_newer_question_a_bare_yes_answers_that_question(
        self, spoken, pool, folders
    ) -> None:
        workers, _, _, clock, _ = pool
        sid, draft = await _email(pool, folders[ACME])
        clock.now += 60
        await workers.ask(sid, kind="guess", title="I left the video out, is it right?")
        for said in ("yes", SAID_1647, "For Castor, yes."):
            assert not workers.spoken_yes(folders[ACME], said), said
        assert workers.spoken_yes(folders[ACME], SAID_1521), "it names the email"
        assert workers.spoken_yes(folders[ACME], "yes send the one to Chris")

    async def test_an_email_asked_after_the_question_is_the_one_discussed(
        self, spoken, pool, folders
    ) -> None:
        workers, sessions, _, clock, _ = pool
        await workers.feed(folders[ACME], ACME, "Write Chris their audit email.")
        sid = sessions.started[0]["sid"]
        await workers.ask(sid, kind="guess", title="I used the short audit, is it right?")
        clock.now += 60
        sid, draft = await _email(pool, folders[ACME])
        assert workers.spoken_yes(folders[ACME], SAID_1647)


class TestTwoEmailsWaiting:
    async def _two(self, pool, folders) -> tuple[int, str, str]:
        sid, first = await _email(pool, folders[ACME])
        _, second = await _email(
            pool, folders[ACME], to="bob@example.com (Bob)", subject="Re: quote", what="Hi Bob"
        )
        return sid, first, second

    async def test_a_plain_yes_reads_both_back_in_one_line_and_approves_neither(
        self, spoken, pool, folders
    ) -> None:
        workers, sessions, posts, _, _ = pool
        await self._two(pool, folders)
        before_posts, before_msgs = len(posts.sent), len(sessions.messages)
        result = await workers.yes("yes", folder=folders[ACME])
        assert result["status"] == "ask"
        assert len(sessions.messages) == before_msgs, "nothing approved"
        assert len(posts.sent) == before_posts + 1, "one read-back post"
        line = posts.sent[-1][0]
        assert "\n" not in line, "one line"
        assert "Chris" in line and "Bob" in line
        assert "first" in line.lower() and "both" in line.lower()
        assert "tap" not in line.lower()
        assert len(workers.waiting_yeses()) == 2

    async def test_the_first_one_then_approves_only_the_first(self, spoken, pool, folders) -> None:
        workers, sessions, _, _, _ = pool
        sid, first, second = await self._two(pool, folders)
        await workers.yes("yes", folder=folders[ACME])
        assert workers.read_back_folder("the first one") == folders[ACME]
        result = await workers.yes("the first one", folder=folders[ACME])
        assert result["status"] == "approved"
        assert [a["draft_id"] for a in result["approved"]] == [first]
        assert workers.verify(sid, first, to=TO, subject=SUBJECT, what=BODY)
        assert not workers.verify(
            sid, second, to="bob@example.com (Bob)", subject="Re: quote", what="Hi Bob"
        )
        [(_, prompt)] = sessions.messages[-1:]
        assert BODY in prompt and "Hi Bob" not in prompt

    @pytest.mark.parametrize(
        ("said", "picks"),
        [("the second one", [1]), ("second", [1]), ("both", [0, 1]), ("the one to Bob", [1])],
    )
    async def test_his_next_words_pick(self, spoken, pool, folders, said, picks) -> None:
        workers, _, _, _, _ = pool
        _, first, second = await self._two(pool, folders)
        await workers.yes("yes", folder=folders[ACME])
        assert workers.read_back_folder(said) == folders[ACME]
        result = await workers.yes(said, folder=folders[ACME])
        assert [a["draft_id"] for a in result["approved"]] == [[first, second][n] for n in picks]

    async def test_without_a_read_back_the_first_one_approves_nothing(
        self, spoken, pool, folders
    ) -> None:
        workers, sessions, _, _, _ = pool
        await self._two(pool, folders)
        assert workers.read_back_folder("the first one") is None
        assert (await workers.yes("the first one", folder=folders[ACME]))["status"] == "ask"
        assert sessions.messages == []

    async def test_no_after_the_read_back_approves_nothing(self, spoken, pool, folders) -> None:
        workers, sessions, _, _, _ = pool
        await self._two(pool, folders)
        await workers.yes("yes", folder=folders[ACME])
        for said in ("no", "wait", "not the first one", "the first one? no"):
            assert workers.read_back_folder(said) is None, said
            assert (await workers.yes(said, folder=folders[ACME]))["status"] == "ask", said
        assert sessions.messages == []

    async def test_a_changed_draft_is_read_back_again(self, spoken, pool, folders) -> None:
        workers, sessions, posts, _, _ = pool
        sid, first, _ = await self._two(pool, folders)
        await workers.yes("yes", folder=folders[ACME])
        # The worker files a new version of Chris's email: it replaces the shown one.
        _, newer = await _email(pool, folders[ACME], what=BODY + "\nP.S. video link")
        before = len(posts.sent)
        result = await workers.yes("the first one", folder=folders[ACME])
        assert result["status"] == "ask", "a shown email changed: read back again"
        assert sessions.messages == [] and len(posts.sent) == before + 1
        assert not workers.verify(sid, first, to=TO, subject=SUBJECT, what=BODY)

    async def test_the_read_back_is_answered_only_soon_after(self, spoken, pool, folders) -> None:
        workers, _, _, clock, _ = pool
        await self._two(pool, folders)
        await workers.yes("yes", folder=folders[ACME])
        clock.now += 60 * 60
        assert workers.read_back_folder("the first one") is None
        assert (await workers.yes("the first one", folder=folders[ACME]))["status"] == "ask"

    async def test_a_scoped_yes_never_touches_another_projects_email(
        self, spoken, pool, folders
    ) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(folders["blue-harbor"], "blue-harbor", "Email the press.")
        six = next(s["sid"] for s in sessions.started if s["working_dir"] == folders["blue-harbor"])
        await workers.ask(six, kind="yes", title="Send the press email?", what="Hi press")
        sid, draft = await _email(pool, folders[ACME])
        result = await workers.yes(SAID_1647, folder=folders[ACME])
        assert [a["project"] for a in result["approved"]] == [ACME]
        assert [y["project"] for y in workers.waiting_yeses()] == ["blue-harbor"]


#: Closing remarks that are not a yes (check 2, 8 Dec 2026: these sent both emails).
CLOSING = [
    "Thanks, that's all",
    "that's all for now",
    "thank you, that's all",
    "ok that's everything",
    "thank you",
]


class TestOnlyAYesOrAPickApproves:
    """Casey, 8 Dec 2026: an approval needs a reply that starts with a yes word, or (right
    after a read-back) a reply that is exactly a pick and nothing else."""

    async def _read_back(self, pool, folders) -> tuple[int, str, str]:
        workers = pool[0]
        sid, first = await _email(pool, folders[ACME])
        _, second = await _email(
            pool, folders[ACME], to="bob@example.com (Bob)", subject="Re: quote", what="Hi Bob"
        )
        assert (await workers.yes("yes", folder=folders[ACME]))["status"] == "ask"
        return sid, first, second

    @pytest.mark.parametrize("said", CLOSING)
    async def test_a_closing_remark_after_the_read_back_approves_nothing(
        self, spoken, pool, folders, said
    ) -> None:
        workers, sessions, _, _, _ = pool
        await self._read_back(pool, folders)
        assert workers.read_back_folder(said) is None, said
        assert not workers.spoken_yes(folders[ACME], said), said
        assert (await workers.yes(said, folder=folders[ACME]))["status"] == "ask", said
        assert sessions.messages == [], "no worker woken"
        assert len(workers.waiting_yeses()) == 2

    @pytest.mark.parametrize("said", [*CLOSING, "ok", "okay", "all good", "approved"])
    async def test_a_closing_remark_with_one_email_waiting_approves_nothing(
        self, spoken, pool, folders, said
    ) -> None:
        workers, _, _, _, _ = pool
        sid, draft = await _email(pool, folders[ACME])
        assert not workers.spoken_yes(folders[ACME], said), said
        await workers.yes(said, folder=folders[ACME])
        assert not workers.verify(sid, draft, to=TO, subject=SUBJECT, what=BODY), said

    @pytest.mark.parametrize(
        ("said", "picks"),
        [
            ("both", [0, 1]),
            ("Both.", [0, 1]),
            ("all", [0, 1]),
            ("all of them", [0, 1]),
            ("send both", [0, 1]),
            ("send all", [0, 1]),
            ("yes all", [0, 1]),
            ("yes both", [0, 1]),
            ("the first one", [0]),
            ("the second one", [1]),
            ("first", [0]),
            ("second", [1]),
            ("Bob", [1]),
            ("quote", [1]),
        ],
    )
    async def test_a_yes_or_an_exact_pick_still_approves(
        self, spoken, pool, folders, said, picks
    ) -> None:
        workers, _, _, _, _ = pool
        _, first, second = await self._read_back(pool, folders)
        assert workers.read_back_folder(said) == folders[ACME], said
        result = await workers.yes(said, folder=folders[ACME])
        assert [a["draft_id"] for a in result["approved"]] == [[first, second][n] for n in picks]

    @pytest.mark.parametrize(
        "said", ["ok both", "both thanks", "all good", "everything", "that's all", "ok all"]
    )
    async def test_a_pick_with_other_words_and_no_yes_approves_nothing(
        self, spoken, pool, folders, said
    ) -> None:
        workers, sessions, _, _, _ = pool
        await self._read_back(pool, folders)
        assert workers.read_back_folder(said) is None, said
        assert (await workers.yes(said, folder=folders[ACME]))["status"] == "ask", said
        assert sessions.messages == []

    @pytest.mark.parametrize("said", ["Do it", "Go ahead", "Send it", "ok send it", "Sure"])
    async def test_the_other_yes_words_send_the_one_email(
        self, spoken, pool, folders, said
    ) -> None:
        workers, _, _, _, _ = pool
        sid, draft = await _email(pool, folders[ACME])
        assert workers.spoken_yes(folders[ACME], said), said
        await workers.yes(said, folder=folders[ACME])
        assert workers.verify(sid, draft, to=TO, subject=SUBJECT, what=BODY), said


class TestWholeEmailInUltraplan:
    async def test_the_whole_email_is_posted_in_order_in_discord_sized_chunks(
        self, spoken, pool, folders
    ) -> None:
        workers, _, posts, _, _ = pool
        lines = (f"Line {n:03d} of Chris's audit email, word for word." for n in range(63))
        body = "\n".join(lines)[:3000]
        assert len(body) == 3000
        await _email(pool, folders[ACME], what=body)
        texts = [text for text, _ in posts.sent]
        assert len(texts) >= 3, "the yes line, then the email in more than one part"
        assert all(len(text) <= 2000 for text in texts)
        shown = "\n".join(texts)
        assert body in shown, "the whole body, word for word"
        positions = [shown.index(f"Line {n:03d} ") for n in range(63)]
        assert positions == sorted(positions), "in order"
        assert TO in shown and SUBJECT in shown
        assert not any("tap" in text.lower() for text in texts)

    async def test_off_by_default_only_the_yes_line(self, pool, folders) -> None:
        workers, _, posts, _, _ = pool
        await _email(pool, folders[ACME])
        assert len(posts.sent) == 1 and BODY not in posts.sent[0][0]


def test_the_brief_carries_the_spoken_yes_and_password_lines() -> None:
    brief = worker_brief(project=ACME, folder="/p/acme", words="go")
    lower = brief.lower()
    assert "spoken yes is the yes" in lower and "never tell them to tap" in lower
    assert "never show a sample or example password" in lower
    assert "tap for the whole text" in lower and "never write" in lower


async def test_the_guess_card_passes_the_decks_checks(pool, folders) -> None:
    workers, sessions, _, _, deck = pool
    await workers.feed(folders["blue-harbor"], "blue-harbor", "Cut the trailer.")
    sid = sessions.started[0]["sid"]
    result = await workers.ask(sid, kind="guess", title="I used blue, is it right?")
    assert result["card_id"], "the Deck took it"
    [(_, [card], _)] = deck.added
    assert card["levelReason"].strip()


_REAL = Path(os.environ.get("DECK_TEST_SERVER", "/home/user/projects/grill-with-ui/server.mjs"))
_NODE = shutil.which("node") or "/home/user/.local/bin/node"


@pytest.mark.skipif(
    not (_REAL.is_file() and Path(_NODE).exists()), reason="the real Deck is not on this machine"
)
async def test_the_guess_and_yes_cards_pass_a_scratch_real_deck(tmp_path: Path) -> None:
    """The real Deck's own checks, on a scratch home (never the live one)."""
    from claude_discord.deck_cards import DeckWriter

    home = tmp_path / "deck-home"
    home.mkdir()
    folder = tmp_path / "proj"
    folder.mkdir()
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    deck = DeckWriter(home=home, server=_REAL, node=_NODE)
    sessions, posts = FakeSessions(), Posts()
    workers = WorkerPool(sessions, root=str(tmp_path / "state"), post=posts, deck=deck)
    await workers.feed(str(folder), "proj", "Go.")
    sid = sessions.started[0]["sid"]
    guess = await workers.ask(sid, kind="guess", title="I used blue, is it right?")
    yes = await workers.ask(sid, kind="yes", title="Send it?", what="Hi", to="Bob", subject="Hi")
    assert guess["card_id"] and yes["card_id"], "no refusal"
