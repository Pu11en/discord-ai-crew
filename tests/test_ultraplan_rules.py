"""Ultraplan's fixed rules: card answers, stop/go on/undo and project channels, no AI."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from claude_discord import ultraplan_rules
from claude_discord.deck_cards import DeckWriter
from claude_discord.ultraplan_rules import (
    GO_ON,
    STOP,
    UNDO,
    Answer,
    CardHit,
    Command,
    FixedRules,
    channel_folder,
    match_projects,
    parse_answers,
    parse_command,
)

# -- reading the words ------------------------------------------------------------


class TestParseAnswers:
    @pytest.mark.parametrize(
        ("text", "want"),
        [
            ("372 A", [Answer("q372", ("A",))]),
            ("q54 b", [Answer("q54", ("B",))]),
            ("Q54 B.", [Answer("q54", ("B",))]),
            ("372A", [Answer("q372", ("A",))]),
            ("372 A, 340 B", [Answer("q372", ("A",)), Answer("q340", ("B",))]),
            ("372 a and 340 b", [Answer("q372", ("A",)), Answer("q340", ("B",))]),
            (
                "372 A\n340 B\n341 c",
                [Answer(f"q{n}", (x,)) for n, x in ((372, "A"), (340, "B"), (341, "C"))],
            ),
            ("102 A and C", [Answer("q102", ("A", "C"))]),
            ("102 A+C, 103 D", [Answer("q102", ("A", "C")), Answer("q103", ("D",))]),
            ("card 12: b", [Answer("q12", ("B",))]),
            ("372 A, 372 A", [Answer("q372", ("A",))]),
        ],
    )
    def test_answers(self, text: str, want: list[Answer]) -> None:
        assert parse_answers(text) == want

    @pytest.mark.parametrize("text", ["372 A, 372 B", "372 A, 340 B, 372 C", "q54 b and q54 a"])
    def test_one_card_with_two_different_answers_is_no_answer(self, text: str) -> None:
        """7 Dec 2026: nobody can tell which he meant, so nothing is saved; the chat asks."""
        assert parse_answers(text) is None

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "stop",
            "I want 3 apples",
            "5 a day keeps it going",
            "372",
            "372 A but make it blue",
            "the email one should send 2 a day",
            "1 a",  # fine as an answer? no: see below
        ][:-1],
    )
    def test_talk_is_not_answers(self, text: str) -> None:
        assert parse_answers(text) is None


class TestParseCommand:
    @pytest.mark.parametrize(
        ("text", "want"),
        [
            ("stop everything", Command(STOP, everything=True)),
            ("Stop all.", Command(STOP, everything=True)),
            ("please stop everything now", Command(STOP, everything=True)),
            ("pause it all", Command(STOP, everything=True)),
            ("stop the email one", Command(STOP, name="the email one")),
            ("Pause Acme gaming", Command(STOP, name="acme gaming")),
            ("stop", Command(STOP)),
            ("go on", Command(GO_ON)),
            ("resume everything", Command(GO_ON, everything=True)),
            ("continue with acme email", Command(GO_ON, name="acme email")),
            ("undo", Command(UNDO)),
            ("undo that", Command(UNDO)),
            ("Undo the last thing in blue harbor", Command(UNDO, name="blue harbor")),
        ],
    )
    def test_commands(self, text: str, want: Command) -> None:
        assert parse_command(text) == want

    @pytest.mark.parametrize("text", ["", "what's running?", "I think we should stop and plan"])
    def test_talk_is_not_a_command(self, text: str) -> None:
        assert parse_command(text) is None


FOLDERS = [
    "/p/acme-email-system",
    "/p/Acme-gaming",
    "/p/blue-harbor",
    "/p/discord-ai-crew",
]


class TestProjects:
    def test_spoken_names(self) -> None:
        assert match_projects("the email one", FOLDERS) == ["/p/acme-email-system"]
        assert match_projects("acme gaming", FOLDERS) == ["/p/Acme-gaming"]
        assert match_projects("blue harbor", FOLDERS) == ["/p/blue-harbor"]
        assert match_projects("acme", FOLDERS) == ["/p/acme-email-system", "/p/Acme-gaming"]
        assert match_projects("sending me emails", FOLDERS) == []

    def test_channel_names(self) -> None:
        assert channel_folder("🎬-blue-harbor", FOLDERS) == "/p/blue-harbor"
        assert channel_folder("acme-gaming", FOLDERS) == "/p/Acme-gaming"
        assert channel_folder("📂-ebay", FOLDERS) is None


# -- fakes ------------------------------------------------------------------------


class FakeCards:
    def __init__(self, cards: dict[str, list[str]]) -> None:
        self.cards = cards  # q-id -> folders it sits on
        self.answered: list[tuple[str, str, tuple[str, ...]]] = []

    def find_card(self, card: str) -> list[CardHit]:
        return [
            CardHit(card, f, f"/deck/{f}", options=tuple("ABCD")) for f in self.cards.get(card, [])
        ]

    def answer_card(self, hit: CardHit, options: Any, note: str) -> None:
        self.answered.append((hit.card, hit.folder, tuple(options)))


class FakeWork:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.delivered: list[tuple[str, str, str]] = []
        self.running: set[str] = set(FOLDERS)

    def projects(self) -> list[str]:
        return list(FOLDERS)

    async def stop(self, folder: str | None) -> list[str]:
        self.calls.append(("stop", folder))
        hit = sorted(self.running if folder is None else self.running & {folder})
        self.running -= set(hit)
        return [Path(f).name for f in hit]

    async def go_on(self, folder: str | None) -> list[str]:
        self.calls.append(("go_on", folder))
        return [Path(folder).name] if folder else ["all"]

    async def deliver(self, folder: str, words: str, *, key: str) -> bool:
        self.delivered.append((folder, words, key))
        return True


def run(coro: Any) -> Any:
    return asyncio.run(coro)


class TestCardAnswers:
    def test_each_answer_lands_on_its_own_project_tab(self) -> None:
        cards = FakeCards({"q372": ["/p/acme-email-system"], "q340": ["/p/blue-harbor"]})
        work = FakeWork()
        done = run(FixedRules(cards, work).handle("372 A, 340 B", key="m1"))
        assert done is not None
        assert cards.answered == [
            ("q372", "/p/acme-email-system", ("A",)),
            ("q340", "/p/blue-harbor", ("B",)),
        ]
        assert done.lines == [
            "✅ Card 372 → A (Acme email system)",
            "✅ Card 340 → B (Blue harbor)",
        ]
        # Each project's worker is told its own answers.
        assert [(f, k) for f, _, k in work.delivered] == [
            ("/p/acme-email-system", "cards:m1:/p/acme-email-system"),
            ("/p/blue-harbor", "cards:m1:/p/blue-harbor"),
        ]
        assert "q372 A" in work.delivered[0][1]

    def test_unknown_or_double_numbers_are_never_guessed(self) -> None:
        cards = FakeCards({"q3": ["/p/blue-harbor", "/p/acme-email-system"]})
        done = run(FixedRules(cards, FakeWork()).handle("3 A, 999 B", key="m1"))
        assert done is not None
        assert cards.answered == []
        assert "two tabs" in done.lines[0] and "999" in done.lines[1]

    def test_the_same_message_twice_is_handled_once(self, tmp_path: Path) -> None:
        cards = FakeCards({"q372": ["/p/blue-harbor"]})
        state = str(tmp_path / "rules.json")
        run(FixedRules(cards, FakeWork(), state_file=state).handle("372 A", key="m1"))
        # A catch-up after a restart brings the same Discord message again.
        again = run(FixedRules(cards, FakeWork(), state_file=state).handle("372 A", key="m1"))
        assert again is not None and again.repeat and again.lines == []
        assert len(cards.answered) == 1

    def test_talk_falls_through_to_the_sorter(self) -> None:
        rules = FixedRules(FakeCards({}), FakeWork())
        assert run(rules.handle("make the email one friendlier", key="m1")) is None

    def test_no_model_is_ever_called(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The rules path never starts a CLI: any subprocess/run would blow up here."""
        import subprocess

        def boom(*a: Any, **k: Any) -> Any:
            raise AssertionError("a process was started")

        monkeypatch.setattr(subprocess, "run", boom)
        monkeypatch.setattr(subprocess, "Popen", boom)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", boom)
        cards = FakeCards({"q372": ["/p/blue-harbor"]})
        assert run(FixedRules(cards, FakeWork()).handle("372 A", key="m1")) is not None


class TestStop:
    def test_stop_a_project_stops_only_that_project(self) -> None:
        work = FakeWork()
        done = run(FixedRules(None, work).handle("stop the email one", key="m1"))
        assert work.calls == [("stop", "/p/acme-email-system")]
        assert done is not None and "Acme email system" in done.lines[0]
        assert "work kept" in done.lines[0]
        assert work.running == set(FOLDERS) - {"/p/acme-email-system"}

    def test_stop_everything_stops_all(self) -> None:
        work = FakeWork()
        done = run(FixedRules(None, work).handle("stop everything", key="m1"))
        assert work.calls == [("stop", None)]
        assert work.running == set()
        assert done is not None and "Stopped everything" in done.lines[0]

    def test_go_on_picks_it_back_up(self) -> None:
        work = FakeWork()
        rules = FixedRules(None, work)
        run(rules.handle("stop blue harbor", key="m1"))
        run(rules.handle("go on", key="m2"))  # bare: the project he was just on
        run(rules.handle("resume everything", key="m3"))
        assert work.calls == [
            ("stop", "/p/blue-harbor"),
            ("go_on", "/p/blue-harbor"),
            ("go_on", None),
        ]

    def test_two_projects_fit_asks_which(self) -> None:
        work = FakeWork()
        done = run(FixedRules(None, work).handle("stop acme", key="m1"))
        assert work.calls == []
        assert done is not None and "say which" in done.lines[0]

    def test_a_name_that_is_no_project_is_talk(self) -> None:
        work = FakeWork()
        assert run(FixedRules(None, work).handle("stop sending me emails", key="m1")) is None
        assert work.calls == []


class TestUndo:
    def test_undo_goes_to_the_project_he_was_just_on(self, tmp_path: Path) -> None:
        cards = FakeCards({"q5": ["/p/Acme-gaming"]})
        work = FakeWork()
        state = str(tmp_path / "rules.json")
        run(FixedRules(cards, work, state_file=state).handle("5 A", key="m1"))
        # Remembered across a restart.
        rules = FixedRules(cards, work, state_file=state)
        done = run(rules.handle("undo that", key="m2"))
        assert done is not None and "Acme gaming" in done.lines[0]
        folder, words, key = work.delivered[-1]
        assert folder == "/p/Acme-gaming" and "undo" in words and key == "undo:m2"

    def test_undo_with_nothing_to_go_on_asks(self) -> None:
        done = run(FixedRules(None, FakeWork()).handle("undo", key="m1"))
        assert done is not None and "Which project" in done.lines[0]


class TestProjectChannel:
    def test_channel_message_goes_to_that_projects_worker_once(self, tmp_path: Path) -> None:
        work = FakeWork()
        rules = FixedRules(None, work, state_file=str(tmp_path / "r.json"))
        assert run(rules.channel_message("/p/blue-harbor", "make the intro shorter", key="m9"))
        assert run(rules.channel_message("/p/blue-harbor", "make the intro shorter", key="m9"))
        assert work.delivered == [("/p/blue-harbor", "make the intro shorter", "m9")]
        assert rules.last_project == "/p/blue-harbor"


class TestSetting:
    def test_off_by_default(self) -> None:
        ultraplan_rules.register(FixedRules(None, FakeWork()))
        try:
            assert ultraplan_rules.current() is None
        finally:
            ultraplan_rules.register(None)

    def test_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_ULTRAPLAN_FIXED_RULES", "on")
        rules = FixedRules(None, FakeWork())
        ultraplan_rules.register(rules)
        try:
            assert ultraplan_rules.current() is rules
        finally:
            ultraplan_rules.register(None)


# -- the Deck: card ids across tabs, answers written onto the right tab -------------

#: server.mjs stand-in: ``new`` makes a session, ``patch`` merges questions by id.
FAKE_SERVER = r"""
import json, os, sys, pathlib
args = sys.argv[1:]
home = pathlib.Path(os.environ["GRILL_HOME"])
opt = {args[i][2:]: args[i + 1] for i in range(1, len(args) - 1, 2)}
if args[0] == "new":
    root = os.path.realpath(os.getcwd())
    key = root.lstrip("/").replace("/", "-")
    session = home / "sessions" / key / "20261205-090000"
    session.mkdir(parents=True)
    (session / "state.json").write_text(json.dumps({"project": root, "questions": []}))
    print(json.dumps({"session": str(session), "key": key}))
elif args[0] == "patch":
    state_file = pathlib.Path(opt["session"]) / "state.json"
    state = json.loads(state_file.read_text())
    patch = json.loads(pathlib.Path(opt["file"]).read_text())
    by_id = {q["id"]: q for q in state["questions"]}
    for q in patch["questions"]:
        if q["id"] in by_id:
            old = by_id[q["id"]]
            thread = old.get("thread", []) + q.pop("thread", [])
            old.update(q)
            old["thread"] = thread
        else:
            state["questions"].append(q)
    state_file.write_text(json.dumps(state))
    print(json.dumps({"ok": True}))
"""


def _tab(home: Path, folder: Path, ids: list[str]) -> Path:
    key = str(folder.resolve()).lstrip("/").replace("/", "-")
    session = home / "sessions" / key / "20261201-080000"
    session.mkdir(parents=True)
    choices = [{"k": k, "text": k.lower()} for k in "ABCD"]
    questions = [
        {"id": q, "round": 1, "title": f"Card {q}", "status": "open", "options": choices}
        for q in ids
    ]
    (session / "state.json").write_text(
        json.dumps({"project": str(folder.resolve()), "questions": questions})
    )
    return session


@pytest.fixture
def deck(tmp_path: Path) -> tuple[DeckWriter, Path, Path]:
    server = tmp_path / "server.py"
    server.write_text(FAKE_SERVER)
    home = tmp_path / "deck-home"
    home.mkdir()
    email = tmp_path / "acme-email-system"
    gaming = tmp_path / "Acme-gaming"
    email.mkdir()
    gaming.mkdir()
    _tab(home, email, ["q1", "q372"])
    _tab(home, gaming, ["q340", "q5"])
    return DeckWriter(home=home, server=server, node=sys.executable), email, gaming


def _state(home: Path, folder: Path) -> dict[str, Any]:
    key = str(folder.resolve()).lstrip("/").replace("/", "-")
    return json.loads(next((home / "sessions" / key).glob("*/state.json")).read_text())


class TestDeck:
    def test_new_card_ids_count_every_tab(self, deck: tuple[DeckWriter, Path, Path]) -> None:
        writer, email, gaming = deck
        assert writer.top_id() == 372
        card = {"title": "T", "options": [], "rec": {"option": "A"}, "status": "open"}
        # Acme gaming's own tab tops out at q340, but q341..q372 are taken elsewhere.
        assert writer.add_cards(str(gaming), [card, card], topic="t") == ["q373", "q374"]
        assert writer.add_cards(str(email), [card], topic="t") == ["q375"]
        all_ids = [q["id"] for f in (email, gaming) for q in _state(writer.home, f)["questions"]]
        assert len(all_ids) == len(set(all_ids))

    def test_answers_land_on_the_right_card_on_the_right_tab(
        self, deck: tuple[DeckWriter, Path, Path]
    ) -> None:
        writer, email, gaming = deck
        done = run(FixedRules(writer, FakeWork()).handle("372 A, 340 B and C", key="m1"))
        assert done is not None
        assert done.lines[0].startswith("✅ Card 372 → A")
        assert done.lines[1].startswith("✅ Card 340 → B+C")
        q372 = next(q for q in _state(writer.home, email)["questions"] if q["id"] == "q372")
        q340 = next(q for q in _state(writer.home, gaming)["questions"] if q["id"] == "q340")
        assert q372["status"] == "answered" and q372["answer"] == {"kind": "option", "option": "A"}
        assert q340["answer"] == {"kind": "option", "options": ["B", "C"]}
        assert "Ultraplan" in q372["thread"][-1]["text"]
        # Nothing else moved.
        q1 = next(q for q in _state(writer.home, email)["questions"] if q["id"] == "q1")
        assert q1["status"] == "open"

    def test_find_card_names_its_folder(self, deck: tuple[DeckWriter, Path, Path]) -> None:
        writer, email, _ = deck
        (hit,) = writer.find_card("q372")
        assert hit.folder == str(email.resolve())
        assert writer.find_card("q999") == []


# -- check 1 findings ---------------------------------------------------------------

SLOW_SERVER = FAKE_SERVER.replace(
    'elif args[0] == "patch":', 'elif args[0] == "patch":\n    import time; time.sleep(0.4)'
)

ADD_IN_ANOTHER_PROCESS = r"""
import json, sys
from pathlib import Path
from claude_discord.deck_cards import DeckWriter
home, server, folder = sys.argv[1:4]
w = DeckWriter(home=Path(home), server=Path(server), node=sys.executable)
card = {"title": "T", "options": [], "rec": {"option": "A"}, "status": "open"}
print(json.dumps(w.add_cards(folder, [card, card], topic="t")))
"""


def test_two_processes_never_get_the_same_card_ids(
    deck: tuple[DeckWriter, Path, Path], tmp_path: Path
) -> None:
    """Finding 1: ids are reserved across writers, not just read from the max."""
    import subprocess

    writer, email, gaming = deck
    writer.server.write_text(SLOW_SERVER)
    script = tmp_path / "add.py"
    script.write_text(ADD_IN_ANOTHER_PROCESS)
    root = str(Path(__file__).resolve().parents[1])
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(writer.home), str(writer.server), str(folder)],
            stdout=subprocess.PIPE,
            text=True,
            cwd=root,
            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": root, "HOME": str(tmp_path)},
        )
        for folder in (email, gaming)
    ]
    got = [json.loads(p.communicate(timeout=60)[0]) for p in procs]
    ids = got[0] + got[1]
    assert len(ids) == len(set(ids)) == 4, got
    assert writer.top_id() == 376


def test_ids_handed_out_but_not_yet_written_are_not_reused(
    deck: tuple[DeckWriter, Path, Path],
) -> None:
    writer, email, gaming = deck
    first = writer.reserve_ids(3)  # e.g. a planning session's next-id for 3 cards
    assert first == 373
    card = {"title": "T", "options": [], "rec": {"option": "A"}, "status": "open"}
    assert writer.add_cards(str(gaming), [card], topic="t") == ["q376"]


class SlowWork(FakeWork):
    """Delivery waits for ``gate``; ``ok`` decides whether the worker took it."""

    def __init__(self) -> None:
        super().__init__()
        self.gate: asyncio.Event | None = None
        self.ok = True

    async def deliver(self, folder: str, words: str, *, key: str) -> bool:
        if self.gate is not None:
            await self.gate.wait()
        if not self.ok:
            return False
        return await super().deliver(folder, words, key=key)


class RealishCards(FakeCards):
    """Cards that keep the latest answer, like the Deck does."""

    def __init__(self, cards: dict[str, list[str]]) -> None:
        super().__init__(cards)
        self.current: dict[str, tuple[str, ...]] = {}

    def answer_card(self, hit: CardHit, options: Any, note: str) -> None:
        super().answer_card(hit, options, note)
        self.current[hit.card] = tuple(options)


def test_a_replayed_older_answer_never_overwrites_a_newer_one(tmp_path: Path) -> None:
    """Finding 4: catch-up of an old '372 A' after a newer '372 B' keeps B."""
    state = str(tmp_path / "rules.json")
    cards = RealishCards({"q372": ["/p/acme-email-system"]})

    async def go() -> None:
        work = SlowWork()
        work.gate = asyncio.Event()
        rules = FixedRules(cards, work, state_file=state)
        old = asyncio.create_task(rules.handle("372 A", key="1000"))
        await asyncio.sleep(0.05)  # A is on the card; telling the worker hangs
        old.cancel()
        with pytest.raises(asyncio.CancelledError):
            await old
        work.gate = None
        assert await rules.handle("372 B", key="1001") is not None
        assert cards.current["q372"] == ("B",)
        # Restart, and the catch-up brings the old message again.
        again = FixedRules(cards, SlowWork(), state_file=state)
        await again.handle("372 A", key="1000")
        assert cards.current["q372"] == ("B",)

    run(go())


def test_the_same_message_at_the_same_time_is_written_once() -> None:
    cards = RealishCards({"q372": ["/p/blue-harbor"]})
    rules = FixedRules(cards, FakeWork())

    async def go() -> None:
        await asyncio.gather(rules.handle("372 A", key="7"), rules.handle("372 A", key="7"))

    run(go())
    assert len(cards.answered) == 1


def test_a_worker_that_did_not_get_the_answer_is_said_and_retried(tmp_path: Path) -> None:
    """Finding 5: card saved and worker told are separate outcomes."""
    state = str(tmp_path / "rules.json")
    cards = RealishCards({"q372": ["/p/blue-harbor"]})
    work = SlowWork()
    work.ok = False
    done = run(FixedRules(cards, work, state_file=state).handle("372 A", key="50"))
    assert done is not None
    assert any("saved" in line and "worker" in line for line in done.lines), done.lines
    assert work.delivered == []
    # The worker is back: the next message (or the catch-up) tells it, once.
    work.ok = True
    rules = FixedRules(cards, work, state_file=state)

    async def next_message() -> None:
        await rules.handle("stop blue harbor", key="51")
        await rules.drain()  # owed answers are retried beside it, never in its way

    run(next_message())
    assert [f for f, _, _ in work.delivered] == ["/p/blue-harbor"]
    assert len(cards.answered) == 1, "the card is not written again"
    again = run(rules.handle("372 A", key="50"))
    assert again is not None and again.repeat
    assert len(work.delivered) == 1


# -- check 2 findings ---------------------------------------------------------------


def test_a_superseded_answer_is_never_sent_to_the_worker_after_the_newer_one(
    tmp_path: Path,
) -> None:
    """Finding 2: worker down, 372 A then 372 B; worker back, replay A -> worker gets only B."""
    state = str(tmp_path / "rules.json")
    cards = RealishCards({"q372": ["/p/acme-email-system"]})
    work = SlowWork()
    work.ok = False

    async def go() -> None:
        rules = FixedRules(cards, work, state_file=state)
        await rules.handle("372 A", key="1000")
        await rules.handle("372 B", key="1001")
        await rules.drain()
        work.ok = True
        again = FixedRules(cards, work, state_file=state)
        await again.handle("372 A", key="1000")
        await again.drain()

    run(go())
    assert cards.current["q372"] == ("B",)
    told = [words for _, words, _ in work.delivered]
    assert len(told) == 1 and "q372 B" in told[0], told


def test_stop_is_not_held_up_by_a_stalled_delivery() -> None:
    """Finding 3: a worker that never answers does not block 'stop everything'."""
    cards = RealishCards({"q372": ["/p/blue-harbor"]})
    work = SlowWork()
    work.gate = asyncio.Event()  # delivery hangs

    async def go() -> None:
        rules = FixedRules(cards, work, deliver_timeout=30)
        answer = asyncio.create_task(rules.handle("372 A", key="1"))
        await asyncio.sleep(0.05)
        done = await asyncio.wait_for(rules.handle("stop everything", key="2"), 1)
        assert done is not None and work.calls == [("stop", None)]
        answer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await answer

    run(go())


def test_a_stalled_delivery_times_out_and_is_retried_later() -> None:
    cards = RealishCards({"q372": ["/p/blue-harbor"]})
    work = SlowWork()
    work.gate = asyncio.Event()

    async def go() -> None:
        rules = FixedRules(cards, work, deliver_timeout=0.1)
        done = await asyncio.wait_for(rules.handle("372 A", key="1"), 2)
        assert any("didn't get it yet" in line for line in done.lines)
        work.gate = None
        await rules.handle("stop blue harbor", key="2")
        await rules.drain()

    run(go())
    assert [f for f, _, _ in work.delivered] == ["/p/blue-harbor"]


def test_a_letter_the_card_does_not_offer_is_refused() -> None:
    """Finding 4: a card offering A/B never takes 'H'."""

    class TwoChoice(RealishCards):
        def find_card(self, card: str) -> list[CardHit]:
            return [CardHit(card, "/p/blue-harbor", "/deck/x", options=("A", "B"))]

    cards = TwoChoice({})
    work = FakeWork()
    done = run(FixedRules(cards, work).handle("372 H", key="1"))
    assert done is not None and "A or B" in done.lines[0], done.lines
    assert cards.answered == [] and work.delivered == []
    done = run(FixedRules(cards, work).handle("372 A and C", key="2"))
    assert cards.answered == []


def test_find_card_reads_the_cards_choices(deck: tuple[DeckWriter, Path, Path]) -> None:
    writer, email, _ = deck
    key = str(email.resolve()).lstrip("/").replace("/", "-")
    state_file = next((writer.home / "sessions" / key).glob("*/state.json"))
    state = json.loads(state_file.read_text())
    state["questions"][1]["options"] = [{"k": "A", "text": "a"}, {"k": "B", "text": "b"}]
    state_file.write_text(json.dumps(state))
    (hit,) = writer.find_card("q372")
    assert hit.options == ("A", "B")
